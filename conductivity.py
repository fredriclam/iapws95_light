''' Conductivity following IAPWS release 2011

Pure python implementation of conductivity. Written in a Cython
style for porting if performance is necessary in the future, though
computation is typically bottlenecked by evaluating the Helmholtz
potential instead.

In this implementation, conductivity is denoted ld for
lambda, to avoid ambiguity with python keyword lambda.


'''

import numpy as np
sqrt = np.sqrt
exp = np.exp
pi = np.pi
arctan = np.arctan
arccos = np.arccos
sin = np.sin
abs = np.abs
log = np.log # Natural log
tan = np.tan

import iapws95_light.float_phi_functions as float_phi_functions
import iapws95_light.float_mix_functions as float_mix_functions

Tc = 647.096
pc = 22.064e6
rhoc = 322.0
ldstar = 1e-3
mustar = 1e-6
R = 0.46151805e3

# Hk coefficients for mu0 (with numerator factor 100 included)
H0 = [
  1.677_52 / 100.0,
  2.204_62 / 100.0,
  0.636_656_4 / 100.0,
 -0.241_605 / 100.0,
]

# Hij coefficients for mu1
H1 = [
  5.200_94E-01, 2.225_31E-01, -2.813_78E-01, 1.619_13E-01, -3.253_72E-02, 0,             0,
  8.508_95E-02, 9.991_15E-01, -9.068_51E-01, 2.573_99E-01,  0,            0,             0,
 -1.083_74E+00, 1.887_97E+00, -7.724_79E-01, 0,             0,            0,             0,
 -2.895_55E-01, 1.266_13E+00, -4.898_37E-01, 0,             6.984_52E-02, 0,            -4.356_73E-03,
  0,            0,            -2.570_40E-01, 0,             0,            8.721_02E-03,  0,
  0,            1.205_73E-01, 0,             0,             0,            0,            -5.932_64E-04,
]

# Lk coefficients for lambda0
L0 = [
  2.443_221e-3,
  1.323_095e-2,
  6.770_357e-3,
  -3.454_586e-3,
  4.096_266e-4,
]

# Lij coefficients for lambda1
L1 = [
  1.603_973_57, -0.646_013_523, 0.111_443_906, 0.102_997_357,  -0.050_412_363_4,  0.006_098_592_58,
  2.337_718_42, -2.788_437_78,  1.536_161_67, -0.463_045_512,   0.083_282_701_9, -0.007_192_012_45,
  2.196_505_29, -4.545_807_85,  3.557_772_44, -1.409_449_78,    0.275_418_278,   -0.020_593_881_6,
 -1.210_513_78,  1.608_129_89, -0.621_178_141, 0.071_637_322_4, 0.0,              0.0,
 -2.720_337_0,   4.575_863_31, -3.183_692_45,  1.116_834_8,    -0.192_683_05,     0.012_913_842,
     ]

# Critical enhancement constants
L2 = 177.8514     # AKA capital Lambda for critical enhancement
qc_visc_inv = 1.9e-9          # Inverse of qc_visc [m]
qc_visc = 1.0 / qc_visc_inv   # Reference wavenumber for critical fluctuations (used in viscosity model) [m^{-1}]
qd_visc_inv = 1.1e-9          # Inverse of qd_visc [m]
qd_visc = 1.0 / qd_visc_inv   # Adjustable Debye cutoff wavenumber for viscosity [m^{-1}]
qd_therm_inv = 0.40e-9        # Inverse of qd_therm [m]
qd_therm = 1.0 / qd_therm_inv # Adjustable Debye cutoff wavenumber for thermal conductivity [m^{-1}]

nu = 0.630
gamma = 1.239
xi0 = 0.13e-9     # Reference correlation length [m]
Gamma0 = 0.06     # Reference susceptibility
ldbc = 0.197      # Reference thermal conductivity lambda_b^c [W / (m K)]
dpdTc = 0.267e6   # (dp/dT)_rho at critical density [Pa / K]
mubc = 39.3e-6    # Background viscosity at critical [Pa s]
TRbar = 1.5       # Reference temperature, nondimensionalized, above critical fluctuations
x_mu = 0.068      # Coefficient for supercritical viscosity enhancement

# Standard threshold for switching to Taylor expansion in thermal conductivity
xi_min = 0.381_701_641_6e-9 # [m]

def thermal_conductivity_viscosity(rho, T):
  ''' Return viscosity by dispatching to viscosity_pure in pure phase, or
  return -1.0 if state is liquid-vapour equilibrium. '''
  if T < Tc:
    sat_tup = float_phi_functions.prho_sat(T)
    if sat_tup["rho_satv"] <= rho and rho <= sat_tup["rho_satl"]:
      return -1.0, -1.0
    
  return thermal_conductivity_viscosity_pure(rho, T)

def thermal_conductivity_viscosity_pure(rho, T):
  ''' Returns both conductivity and viscosity as a function of
  (rho, T). Since conductivity requires the computation of
  viscosity, both are returned. '''
  # Nondimensionals
  Tbar = T/Tc
  rhobar = rho / rhoc

  ''' Compute viscosity '''

  ''' Compute mu0 for dilute-gas viscosity '''
  denom = 0
  Tk = 1.0
  for i in range(4):
    denom += H0[i] / Tk
    Tk *= Tbar
  mu0 = sqrt(Tbar) / denom

  ''' Compute mu1 for finite-density contribution '''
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


  ''' Compute critical enhancement factor '''

  # Compute correlation length xi at given conditions
  grad_p = float_mix_functions.grad_p_tv(T, 1.0/rho)
  dpdT, dpdv = grad_p["first"], grad_p["second"]
  drhodp_T = -(rho * rho) / dpdv
  zetaT = drhodp_T / rhoc * pc
  grad_p = float_mix_functions.grad_p_tv(TRbar * Tc, 1.0/rho)
  dpdT, dpdv = grad_p["first"], grad_p["second"]
  drhodp_T = -(rho * rho) / dpdv
  zetaTR = drhodp_T / rhoc * pc
  Deltachi = rhobar * (zetaT - zetaTR * TRbar / Tbar)
  if Deltachi < 0.0:
    Deltachi = 0.0

  xi = xi0 * (Deltachi / Gamma0) ** (nu/gamma)
  # Compute nondimensional correlation length
  yd = qd_visc * xi
  yc = qc_visc * xi

  if xi > xi_min:
    # Compute nonlinear term
    psiD = arccos(1.0 / sqrt(1.0 + yd*yd))
    w = sqrt(abs((yc - 1.0) / (yc + 1.0))) * tan(0.5 * psiD)
    if yc > 1:
      Lw = log((1+w) / (1-w))
    else:
      Lw = 2.0 * arctan(abs(w))

    Y = (1/12.0) * sin(3.0 * psiD)
    Y -= 1.0 / (4.0 * yc) * sin (2.0 * psiD)
    Y += 1.0 / (yc * yc) * (1.0 - 1.25 * yc * yc) * sin(psiD)
    Y -= 1.0 / (yc * yc * yc) * (
      (1.0 - 1.5 * yc * yc) * psiD - abs(yc * yc - 1.0)**1.5 * Lw
    )
  else:
    # Use Taylor expansion around xi = 0
    Y = 0.2 * yc * (yd * yd * yd * yd * yd) * (
      1.0 - yc + (yc * yc) - 765.0/504.0 * yd * yd
    )

  mu2 = exp(x_mu * Y)
  mubar = mu0 * mu1 * mu2

  # Compute ld0 (lambda0) for dilute-gas conductivity
  denom = 0
  Tk = 1.0
  for i in range(5):
    denom += L0[i] / Tk
    Tk *= Tbar
  ld0 = sqrt(Tbar) / denom

  # Compute finite-density contribution ld1 (lambda 1)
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

  # Compute critical enhancement ld2 (lambda 2)
  _c_p = float_phi_functions.c_p(rho, T)

  # Compute nondimensional correlation length for thermal conductivity
  y = qd_therm * xi

  if y < 1.2e-7:
    Z = 0.0
  else:
    _c_v = float_phi_functions.c_v(rho, T)
    kappa = _c_p / _c_v
    Z = ((1.0 - 1.0 / kappa) * arctan(y) + y/kappa
         - (1 - exp(-1.0 / (1.0 / y + y * y / (3.0 * rhobar * rhobar)))))
    Z *= 2.0 / (pi * y)
  
  ld2 = L2 * rhobar * (_c_p / R) * Tbar / mubar * Z

  # Correlating equation
  return (ld0 * ld1 + ld2) * ldstar, mubar * mu0