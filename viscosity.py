''' Viscosity following IAPWS new international formulation 2009

Pure python implementation of viscosity. Written in a Cython
style for porting if performance is necessary in the future, though
computation is typically bottlenecked by evaluating the Helmholtz
potential instead.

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

# Hk coefficients for mu1
H1 = [
  5.200_94E-01, 2.225_31E-01, -2.813_78E-01, 1.619_13E-01, -3.253_72E-02, 0,             0,
  8.508_95E-02, 9.991_15E-01, -9.068_51E-01, 2.573_99E-01,  0,            0,             0,
 -1.083_74E+00, 1.887_97E+00, -7.724_79E-01, 0,             0,            0,             0,
 -2.895_55E-01, 1.266_13E+00, -4.898_37E-01, 0,             6.984_52E-02, 0,            -4.356_73E-03,
  0,            0,            -2.570_40E-01, 0,             0,            8.721_02E-03,  0,
  0,            1.205_73E-01, 0,             0,             0,            0,            -5.932_64E-04,
]

# Critical enhancement constants
qc_inv = 1.9e-9   # [m]
qc = 1.0 / qc_inv # [m^{-1}]
qd_inv = 1.1e-9   # [m]
qd = 1.0 / qd_inv
nu = 0.630
gamma = 1.239
xi0 = 0.13e-9     # Reference correlation length [m]
Gamma0 = 0.06     # Reference susceptibility
ldbc = 0.197      # Reference thermal conductivity lambda_b^c (W / (m K))
dpdTc = 0.267e6   # (dp/dT)_rho at critical density [Pa / K]
mubc = 39.3e-6    # Background viscosity at critical [Pa s]
TRbar = 1.5       # Reference temperature, nondimensionalized, above critical fluctuations
x_mu = 0.068      # Coefficient for supercritical enhancement

# Standard threshold for switching to Taylor expansion
xi_min = 0.381_701_641_6e-9 # [m]

def viscosity(rho, T, crit_enhancement=True):
  ''' Return viscosity by dispatching to viscosity_pure in pure phase, or
  return -1.0 if state is liquid-vapour equilibrium. '''
  if T < Tc:
    sat_tup = float_phi_functions.prho_sat(T)
    if sat_tup["rho_satv"] <= rho and rho <= sat_tup["rho_satl"]:
      return -1.0
    
  return viscosity_pure(rho, T, crit_enhancement=crit_enhancement)

def viscosity_pure(rho, T, crit_enhancement=True):
  # Nondimensionals
  Tbar = T/Tc
  rhobar = rho / rhoc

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
  yd = qd * xi
  yc = qc * xi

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

  # Correlating equation
  if crit_enhancement:
    return mu0 * mu1 * mu2 * mustar
  else:
    return mu0 * mu1 * mustar
