#cython: language_level=3

cimport cython
include "float_mix_functions.pyx"
# Inclusion replaces:
# ctypedef double DTYPE_t

cdef extern from "math.h":
  double exp(double x)
  double log(double x)
  double fabs(double x)
  double atan(double x)
  double acos(double x)
  double sin(double x)
  double tan(double x)

# Hk coefficients for mu0 (with numerator factor 100 included)
cdef DTYPE_t[4] H0 = [
  1.677_52E-2,
  2.204_62E-2,
  0.636_656_4E-2,
 -0.241_605E-2,]

# H_ij coefficients for mu1
cdef DTYPE_t[42] H1 = [
  5.200_94E-01, 2.225_31E-01, -2.813_78E-01, 1.619_13E-01, -3.253_72E-02, 0,             0,
  8.508_95E-02, 9.991_15E-01, -9.068_51E-01, 2.573_99E-01,  0,            0,             0,
 -1.083_74E+00, 1.887_97E+00, -7.724_79E-01, 0,             0,            0,             0,
 -2.895_55E-01, 1.266_13E+00, -4.898_37E-01, 0,             6.984_52E-02, 0,            -4.356_73E-03,
  0,            0,            -2.570_40E-01, 0,             0,            8.721_02E-03,  0,
  0,            1.205_73E-01, 0,             0,             0,            0,            -5.932_64E-04,
]

# Lk coefficients for lambda0
cdef DTYPE_t[5] L0 = [
  2.443_221E-3,
  1.323_095E-2,
  6.770_357E-3,
  -3.454_586E-3,
  4.096_266E-4,
]

# Lij coefficients for lambda1
cdef DTYPE_t[30] L1 = [
  1.603_973_57, -0.646_013_523, 0.111_443_906, 0.102_997_357,  -0.050_412_363_4,  0.006_098_592_58,
  2.337_718_42, -2.788_437_78,  1.536_161_67, -0.463_045_512,   0.083_282_701_9, -0.007_192_012_45,
  2.196_505_29, -4.545_807_85,  3.557_772_44, -1.409_449_78,    0.275_418_278,   -0.020_593_881_6,
 -1.210_513_78,  1.608_129_89, -0.621_178_141, 0.071_637_322_4, 0.0,              0.0,
 -2.720_337_0,   4.575_863_31, -3.183_692_45,  1.116_834_8,    -0.192_683_05,     0.012_913_842,
]

cdef DTYPE_t PI = 3.141_592_653_589_793
cdef DTYPE_t ldstar = 1e-3 # Reference heat conductivity (lambda) W/(m K)
cdef DTYPE_t mustar = 1e-6 # Reference viscosity (mu) (Pa s)

# Critical enhancement constants
cdef DTYPE_t L2 = 177.8514                 # AKA capital Lambda for critical enhancement
cdef DTYPE_t qc_visc_inv = 1.9e-9          # Inverse of qc_visc [m]
cdef DTYPE_t qc_visc = 1.0 / qc_visc_inv   # Reference wavenumber for critical fluctuations (used in viscosity model) [m^{-1}]
cdef DTYPE_t qd_visc_inv = 1.1e-9          # Inverse of qd_visc [m]
cdef DTYPE_t qd_visc = 1.0 / qd_visc_inv   # Adjustable Debye cutoff wavenumber for viscosity [m^{-1}]
cdef DTYPE_t qd_therm_inv = 0.40e-9        # Inverse of qd_therm [m]
cdef DTYPE_t qd_therm = 1.0 / qd_therm_inv # Adjustable Debye cutoff wavenumber for thermal conductivity [m^{-1}]

cdef DTYPE_t nu = 0.630
cdef DTYPE_t gamma = 1.239
cdef DTYPE_t xi0 = 0.13e-9     # Reference correlation length [m]
cdef DTYPE_t Gamma0 = 0.06     # Reference susceptibility
cdef DTYPE_t ldbc = 0.197      # Reference thermal conductivity lambda_b^c [W / (m K)]
cdef DTYPE_t dpdTc = 0.267e6   # (dp/dT)_rho at critical density [Pa / K]
cdef DTYPE_t mubc = 39.3e-6    # Background viscosity at critical [Pa s]
cdef DTYPE_t TRbar = 1.5       # Reference temperature, nondimensionalized, above critical fluctuations
cdef DTYPE_t x_mu = 0.068      # Coefficient for supercritical viscosity enhancement

# Standard threshold for switching to Taylor expansion in thermal conductivity
cdef DTYPE_t xi_min = 0.381_701_641_6e-9 # [m]

# Parameter packing
cdef struct TransportStruct:
  DTYPE_t viscosity
  DTYPE_t thermal_conductivity
  DTYPE_t dpdv
  DTYPE_t dpdT
  DTYPE_t c_p
  DTYPE_t c_v

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
cpdef TransportStruct transport_coeffs(DTYPE_t rho, DTYPE_t T):
  ''' Return struct of transport coefficients, including:
  
  
  . '''
  cdef DTYPE_t d = rho / rhoc
  cdef DTYPE_t t = Tc / T
  cdef DTYPE_t _c0, _c1, _c2
  cdef DTYPE_t dsatl = 1.0
  cdef DTYPE_t dsatv = 0
  cdef DTYPE_t sat_atol = 0.5e-2
  cdef Pair sat_pair
  cdef DTYPE_t x

  # Compute approximate saturation curve
  cdef unsigned short i
  if t > 1.0:
    _c0 = 1.0-1.0/t
    _c1 = _c0**(1.0/6.0)
    _c2 = _c1 * _c1
    for i in range(6):
      dsatl += satl_coeffsb[i] * pow_fd(_c2, satl_powsb_times3[i])
      dsatv += satv_coeffsc[i] * pow_fd(_c1, satv_powsc_times6[i])
    dsatv = exp(dsatv)

    # Check if in or near phase equilibrium region
    if d < dsatl + sat_atol and d > dsatv - sat_atol:
      # Compute precise saturation curve and saturation pressure
      sat_pair = rho_sat(T)
      dsatl = sat_pair.first / rhoc
      dsatv = sat_pair.second / rhoc
      if d <= dsatl and d >= dsatv:
        # Compute vapour mass fraction
        x = (1.0 / rho - 1.0 / sat_pair.first) \
             / (1.0 / sat_pair.second - 1.0 / sat_pair.first)
        # Compute mass fraction weighted result
        # l = transport(sat_pair.first, T)
        # Return mass fraction weighted result
        return TransportStruct(-1,-1,-1,-1,-1,-1)

  return transport_coeffs_pure(rho, T)

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
@cython.cdivision(True)
cpdef TransportStruct transport_coeffs_pure(DTYPE_t rho, DTYPE_t T):
  ''' Compute transport coefficients assuming pure phase. '''
  cdef DTYPE_t Tbar, rhobar
  cdef DTYPE_t denom, Tk, inner_sum, outer_sum, Ti, rhoj
  cdef DTYPE_t mu0, mu1, mu2, mubar
  cdef DTYPE_t ld0, ld1, ld2
  cdef DTYPE_t dpdT, dpdv, drhodp_T, zetaT
  cdef DTYPE_t dpdT_TR, dpdv_TR, drhodp_T_TR, zetaTR
  cdef DTYPE_t Deltachi, xi, yd, yc, y
  cdef DTYPE_t psiD, w, Lw, Y, Z
  cdef DTYPE_t _c_p, _c_v, kappa
  cdef Pair grad_p
  cdef unsigned int flat_index, i, j

  # Compute nondimensional quantities
  Tbar = T/Tc
  rhobar = rho / rhoc

  ''' Compute viscosity (1/3): compute mu0 for dilute-gas viscosity '''
  denom = 0
  Tk = 1.0
  for i in range(4):
    denom += H0[i] / Tk
    Tk *= Tbar
  mu0 = sqrt(Tbar) / denom

  ''' Compute viscosity (2/3): compute mu1 for finite-density contribution '''
  # Compute finite-density contribution ld1 (lambda 1)
  flat_index = 0
  outer_sum = 0.0
  Ti = 1.0
  for i in range(6):
    inner_sum = 0.0
    rhoj = 1.0
    for j in range(7):
      inner_sum += H1[flat_index] * rhoj
      rhoj *= (rhobar - 1.0)
      flat_index += 1
    outer_sum += Ti * inner_sum
    Ti *= (1.0/Tbar - 1.0)
  mu1 = exp(rhobar * outer_sum)

  ''' Compute viscosity (3/3): compute critical enhancement factor '''

  # Compute correlation length xi
  grad_p = grad_p_tv(T, 1.0/rho)
  dpdT, dpdv = grad_p.first, grad_p.second
  drhodp_T = -(rho * rho) / dpdv
  zetaT = drhodp_T / rhoc * pc
  grad_p = grad_p_tv(TRbar * Tc, 1.0/rho)
  dpdT_TR, dpdv_TR = grad_p.first, grad_p.second
  drhodp_T_TR = -(rho * rho) / dpdv_TR
  zetaTR = drhodp_T_TR / rhoc * pc
  Deltachi = rhobar * (zetaT - zetaTR * TRbar / Tbar)
  if Deltachi < 0.0:
    Deltachi = 0.0
  xi = xi0 * (Deltachi / Gamma0) ** (nu/gamma)
  # Nondimensionalize correlation length using different reference wavelengths
  yd = qd_visc * xi
  yc = qc_visc * xi

  if xi > xi_min:
    # Compute nonlinear term
    psiD = acos(1.0 / sqrt(1.0 + yd*yd))
    w = sqrt(abs((yc - 1.0) / (yc + 1.0))) * tan(0.5 * psiD)
    if yc > 1:
      Lw = log((1+w) / (1-w))
    else:
      Lw = 2.0 * atan(abs(w))

    Y = (1.0 / 12.0) * sin(3.0 * psiD)
    Y -= 1.0 / (4.0 * yc) * sin (2.0 * psiD)
    Y += 1.0 / (yc * yc) * (1.0 - 1.25 * yc * yc) * sin(psiD)
    Y -= 1.0 / (yc * yc * yc) * (
      (1.0 - 1.5 * yc * yc) * psiD
      - abs(yc * yc - 1.0) * sqrt(abs(yc * yc - 1.0)) * Lw
    )
  else:
    # Use Taylor expansion around xi = 0
    Y = 0.2 * yc * (yd * yd * yd * yd * yd) * (
      1.0 - yc + (yc * yc) - 765.0/504.0 * yd * yd
    )

  mu2 = exp(x_mu * Y)
  # Compute nondimensional viscosity
  mubar = mu0 * mu1 * mu2

  ''' Compute th. cond. (1/3): ld0 (lambda0) for dilute-gas conductivity '''
  denom = 0
  Tk = 1.0
  for i in range(5):
    denom += L0[i] / Tk
    Tk *= Tbar
  ld0 = sqrt(Tbar) / denom

  ''' Compute th. cond. (2/3): ld1 (lambda1) for finite-density contribution '''
  flat_index = 0
  outer_sum = 0.0
  Ti = 1.0
  for i in range(5):
    inner_sum = 0.0
    rhoj = 1.0
    for j in range(6):
      inner_sum += L1[flat_index] * rhoj
      rhoj *= (rhobar - 1.0)
      flat_index += 1
    outer_sum += Ti * inner_sum
    Ti *= (1.0/Tbar - 1.0)
  ld1 = exp(rhobar * outer_sum)

  ''' Compute th. cond. (3/3): ld2 (lambda2) for critical enhancement '''
  _c_p = c_p(rho, T)
  _c_v = c_v(rho, T)
  # Compute nondimensional correlation length for thermal conductivity
  y = qd_therm * xi
  # Set Z to zero when y is sufficiently small
  if y < 1.2e-7:
    Z = 0.0
  else:
    kappa = _c_p / _c_v
    Z = ((1.0 - 1.0 / kappa) * atan(y) + y/kappa
         - (1 - exp(-1.0 / (1.0 / y + y * y / (3.0 * rhobar * rhobar)))))
    Z *= 2.0 / (PI * y)
  ld2 = L2 * rhobar * (_c_p / R) * Tbar / mubar * Z

  return TransportStruct(
    mubar * mustar,                # viscosity
    (ld0 * ld1 + ld2) * ldstar, # thermal_conductivity
    dpdv,                       # dpdv
    dpdT,                       # dpdT
    _c_p,                       # c_p
    _c_v,                       # c_v
  )