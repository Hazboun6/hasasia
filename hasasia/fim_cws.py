"""fim_cws.py - Script to compute model covariance from fisher information matrix"""
import hasasia.sensitivity as hsen
import astropy.constants as c 
import astropy.units as u 
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

cl = c.c.value
G = c.G.value



def freq_evolve(mc: float, fgw: float, toas:np.array)-> np.array:
    r"""Angular orbital frequency evolution

    Args:
        mc (float): Chirp mass of binary [kg]
        fgw (float): Gravitational wave frequency [Hz]
        toas (np.array): Times of rrrival of pulsar [s]

    Returns:
       np.array: \omega(t) = \left[\omega_{0}^{-8/3} - \frac{256}{5}  \left( \frac{G\mathcal{M}_{c}}{c^{3}} \right)^{5/3} t\right]^{-3/8}
    """
    w0 = np.pi * fgw
    return ((w0**(-8/3) - (256/5)*( G* mc/cl**3)**(5/3) * toas)**(-3/8))

def phase_evolve(mc: float, fgw: float, toas: np.array) -> np.array:
    w0 = np.pi * fgw
    c_mc = (G * mc / cl**3)**(5/3)
    x = -(256/5) * c_mc * w0**(8/3) * toas
    return -(1/32) * (w0**(-5/3) / c_mc) * np.expm1((5/8) * np.log1p(x))

def plus_residual(mc:float, fgw:float, toas: np.array, D:float, phi_0:float, psi:float, iota:float)->np.array:
    r"""CW induced timing residual for plus polarization

    Args:
        mc (float): Chirp mass of binary [kg]
        fgw (float): Gravitational wave frequency [Hz]
        toas (np.array): Times of arrival of pulsar [s]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]

    Returns:
        np.array: s_{+}(t)= \frac{(G\mathcal{M}_{c})^{5/3}} {c^{4}D\,\omega(t)^{1/3}} \Biggl\{ -\sin\!\left[2(\Phi(t)-\Phi_{0})\right] (1+\cos^{2}\iota)\cos2\psi -2\cos\!\left[2(\Phi(t)-\Phi_{0})\right] \cos\iota\,\sin2\psi \Biggr\}
    """
    phase = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas)**(1/3)) * ((-np.sin(phase)) *
        (1+np.cos(iota)**2)*np.cos(2*psi) - 2*np.cos(phase)*np.cos(iota)*np.sin(2*psi))
    )

def cross_residual(mc:float, fgw:float, toas:np.array, D:float, phi_0:float, psi:float, iota:float)->np.array:
    r"""CW induced timing residual for cross polarization

    Args:
        mc (float): Chirp mass of binary [kg]
        fgw (float): Gravitational wave frequency [Hz]
        toas (np.array): Times of arrival of pulsar [s]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]

    Returns:
        np.array: s_{\times}(t)= \frac{(G\mathcal{M}_{c})^{5/3}} {c^{4}D\,\omega(t)^{1/3}} \Biggl\{-\sin\!\left[2(\Phi(t)-\Phi_{0})\right] (1+\cos^{2}\iota)\sin2\psi +2\cos\!\left[2(\Phi(t) \Phi_{0})\right] \cos\iota\,\cos2\psi \Biggr\}
    """
    phase = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas)**(1/3)) * 
        ((-np.sin(phase)) * (1+np.cos(iota)**2)*np.sin(2*psi) 
        + 2*np.cos(phase)*np.cos(iota)*np.cos(2*psi))
    )

def antenna(theta:float, phi:float, theta_I:float, phi_I:float)->tuple[float, float]:
    r"""Antenna pattern functions for plus and cross polarizations

    Args:
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad] 

    Returns:
        tuple[float, float]: 
            - F_{I}^{+}(\hat{\Omega}) = \frac{1}{2} \frac{(\hat{m} \cdot \hat{p}_{I})^2-(\hat{n} \cdot \hat{p}_{I})^2}{1+\hat{\Omega} \cdot \hat{p}_{I}}
            - F_{I}^{\times}(\hat{\Omega}) = \frac{(\hat{m} \cdot \hat{p}_{I}) (\hat{n} \cdot\hat{p}_{I})}{1+\hat{\Omega} \cdot \hat{p}_{I}}
    """     
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    m = np.array([-np.sin(phi), np.cos(phi),0])
    n = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])

    plus = 0.5 * (np.dot(m,p_I)**2 - np.dot(n,p_I)**2)/(1+np.dot(omega, p_I))
    cross = (np.dot(m,p_I) * np.dot(n,p_I))/(1+np.dot(omega, p_I))
    return plus, cross

def cw_delay_toas(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float, L_I:float, theta_I:float, phi_I:float, toas:float)->np.array:
    r"""Induced gravitational wave delay in timing residuals, including earth and pulsar term

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: {s}_{I} \left(t; \hat{\Omega} \right) = \sum_{A=+,\times} F_{I}^{A}(\hat{\Omega}) \left[s_{A}(t - \tau_{I})- s_{A}(t) \right]
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    plus_sig_res_earth = plus_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0, psi=psi, iota=iota)
    cross_sig_res_earth = cross_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0, psi=psi, iota=iota)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    #pulsar terms
    plus_sig_res_pulsar = plus_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0, psi=psi, iota=iota)
    cross_sig_res_pulsar = cross_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0, psi=psi, iota=iota)

    #weighting earth and pulsar term by antenna pattern
    plus_con = plus*(plus_sig_res_pulsar-plus_sig_res_earth)
    cross_con = cross*(cross_sig_res_pulsar-cross_sig_res_earth)

    return plus_con + cross_con


def f_func(mc, D):
        return (G*mc)**(5/3)/(cl**4*D)

def f_func_partial_mc(mc, D):
    return 5/3 * ((G*mc)**(2/3)*G)/(cl**4*D)

def g_func(mc, fgw, toas):
    return freq_evolve(mc=mc, fgw=fgw, toas=toas)**(-1/3)

def g_func_partial_mc(mc, fgw, toas):
    return -256/24 * (G/cl**3)**(5/3) * freq_evolve(mc=mc, fgw=fgw, toas=toas)**(7/3) * mc**(2/3) * toas

def h_func(mc, fgw, toas, phi_0, iota, psi):
    phase_e = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        - (np.sin(phase_e) * (1+np.cos(iota)**2) * np.cos(2*psi)) - 
        (2*np.cos(phase_e)*np.cos(iota)*np.sin(2*psi))
    )
    
def h_func_partial_mc(mc, fgw, toas, phi_0, iota, psi):
    phase_e = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_e)) +
            (2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_e))) * 
            (10/3 * 1/mc * (-phase_evolve(mc=mc, fgw=fgw, toas=toas) + freq_evolve(mc=mc, fgw=fgw, toas=toas)*toas))
    )

def j_func(mc, fgw, toas, phi_0, iota, psi):
    phase_e = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        (-np.sin(phase_e)*(1+np.cos(iota)**2)*np.sin(2*psi)) + 
        (2*np.cos(phase_e)*np.cos(iota)*np.cos(2*psi))
    )

def j_func_partial_mc(mc, fgw, toas, phi_0, iota, psi):
    phase_e = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        ((-((1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_e))-
        (2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_e)))*(10/3 
        * 1/mc * (-phase_evolve(mc=mc, fgw=fgw, toas=toas) + freq_evolve(mc=mc, fgw=fgw, toas=toas)*toas)))
    )



def cw_delay_toas_der_mc(mc:float, fgw:float, D:float, phi_0:float, psi:float,
                          iota:float, theta:float, phi:float, L_I:float, 
                          phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to chirp mass.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to chirp mass.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    f_val = f_func(mc=mc, D=D)
    f_der_val = f_func_partial_mc(mc=mc, D=D)

    g_val_e = g_func(mc=mc, fgw=fgw, toas=toas)
    g_der_val_e = g_func_partial_mc(mc=mc, fgw=fgw, toas=toas)
    g_val_p = g_func(mc=mc, fgw=fgw, toas=toas-tau_I)
    g_der_val_p = g_func_partial_mc(mc=mc, fgw=fgw, toas=toas-tau_I)

    h_val_e = h_func(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    h_der_val_e = h_func_partial_mc(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    h_val_p = h_func(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)
    h_der_val_p = h_func_partial_mc(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)

    j_val_e = j_func(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    j_der_val_e = j_func_partial_mc(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    j_val_p = j_func(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)
    j_der_val_p = j_func_partial_mc(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)


    term_1_plus_e = f_der_val * g_val_e * h_val_e
    term_2_plus_e = f_val * g_der_val_e * h_val_e
    term_3_plus_e = f_val * g_val_e * h_der_val_e
    plus_der_e = (term_1_plus_e + term_2_plus_e + term_3_plus_e)

    term_1_cross_e = f_der_val * g_val_e * j_val_e
    term_2_cross_e = f_val * g_der_val_e * j_val_e
    term_3_cross_e = f_val * g_val_e * j_der_val_e
    cross_der_e = (term_1_cross_e + term_2_cross_e + term_3_cross_e)

    term_1_plus_p = f_der_val * g_val_p * h_val_p
    term_2_plus_p = f_val * g_der_val_p * h_val_p
    term_3_plus_p = f_val * g_val_p * h_der_val_p
    plus_der_p = (term_1_plus_p + term_2_plus_p + term_3_plus_p)

    term_1_cross_p = f_der_val * g_val_p * j_val_p
    term_2_cross_p = f_val * g_der_val_p * j_val_p
    term_3_cross_p = f_val * g_val_p * j_der_val_p
    cross_der_p = (term_1_cross_p + term_2_cross_p + term_3_cross_p)

    return plus*(plus_der_p-plus_der_e) + cross*(cross_der_p-cross_der_e)



def k_func(mc, D, fgw, toas):
    return ((G*mc)**(5/3))/(cl**4*D) * freq_evolve(mc=mc, fgw=fgw, toas=toas)**(-1/3)

def k_func_partial_fgw(mc, D, fgw, toas):
    w0 = np.pi*fgw
    return (-np.pi*(G*mc)**(5/3))/(3*cl**4*D) * freq_evolve(mc=mc, fgw=fgw, toas=toas)**(7/3)*w0**(-11/3)

def l_func(mc, fgw, toas, phi_0, iota, psi):
    phase=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return -(np.sin(phase)*(1+np.cos(iota)**2)*np.cos(2*psi))-(2*np.cos(phase)*np.cos(iota)*np.sin(2*psi))

def l_func_partial_fgw(mc, fgw, toas, phi_0, iota, psi):
    w0 = np.pi*fgw
    phase=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        (((10*np.pi*w0**(-8/3))/(96))*(cl**3/(G*mc))**(5/3)*(freq_evolve(mc=mc, fgw=fgw, toas=toas)/w0-1))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase)))
    )

def m_func(mc, fgw, toas, phi_0, iota, psi):
    phase=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return -(np.sin(phase)*(1+np.cos(iota)**2)*np.sin(2*psi)) + (2*np.cos(phase)*np.cos(iota)*np.cos(2*psi))

def m_func_partial_fgw(mc, fgw, toas, phi_0, iota, psi):
    w0 = np.pi*fgw
    phase=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    return (
        ((-10*np.pi/96)*((cl**3)/(G*mc))**(5/3)*w0**(-8/3)*(freq_evolve(mc=mc, fgw=fgw, toas=toas)/w0-1))*
        (((1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase))+(2*np.cos(iota)*np.cos(2*psi)*np.sin(phase)))
    )



def cw_delay_toas_der_fgw(mc:float, fgw:float, D:float, phi_0:float, psi:float, 
                        iota:float, theta:float, phi:float, L_I:float, phi_I:float, 
                        theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to orbital frequency.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to orbital frequency.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    k_val_e =  k_func(mc=mc, D=D, fgw=fgw, toas=toas)
    k_der_val_e = k_func_partial_fgw(mc=mc, D=D, fgw=fgw, toas=toas)
    k_val_p =  k_func(mc=mc, D=D, fgw=fgw, toas=toas-tau_I)
    k_der_val_p = k_func_partial_fgw(mc=mc, D=D, fgw=fgw, toas=toas-tau_I)

    l_val_e = l_func(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    l_der_val_e = l_func_partial_fgw(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    l_val_p = l_func(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)
    l_der_val_p = l_func_partial_fgw(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)

    m_val_e = m_func(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    m_der_val_e = m_func_partial_fgw(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    m_val_p = m_func(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)
    m_der_val_p = m_func_partial_fgw(mc=mc, fgw=fgw, toas=toas-tau_I, phi_0=phi_0, iota=iota, psi=psi)

    term_1_plus_e = k_der_val_e*l_val_e
    term_2_plus_e = k_val_e * l_der_val_e
    plus_der_e = term_1_plus_e+term_2_plus_e

    term_1_cross_e = k_der_val_e*m_val_e
    term_2_cross_e = k_val_e*m_der_val_e
    cross_der_e = term_1_cross_e + term_2_cross_e

    term_1_plus_p = k_der_val_p*l_val_p
    term_2_plus_p = k_val_p * l_der_val_p
    plus_der_p = term_1_plus_p+term_2_plus_p

    term_1_cross_p = k_der_val_p*m_val_p
    term_2_cross_p = k_val_p*m_der_val_p
    cross_der_p = term_1_cross_p + term_2_cross_p

    return plus*(plus_der_p-plus_der_e) + cross*(cross_der_p-cross_der_e)




def cw_delay_toas_der_phi_0(mc:float, fgw:float, D:float, phi_0:float, psi:float, 
    iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to polarization phase.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to polarization phase.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    phase_e=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    phase_p=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)

    term_e = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas)**(1/3))
    term_p = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)**(1/3))

    plus_der_e = term_e*((2*np.cos(phase_e)*(1+np.cos(iota)**2)*np.cos(2*psi))+
        (-4*np.sin(phase_e)*np.cos(iota)*np.sin(2*psi)))
    cross_der_e = term_e*((2*np.cos(phase_e)*(1+np.cos(iota)**2)*np.sin(2*psi))+
        (4*np.sin(phase_e)*np.cos(iota)*np.cos(2*psi)))
    plus_der_p = term_p*((2*np.cos(phase_p)*(1+np.cos(iota)**2)*np.cos(2*psi))+
        (-4*np.sin(phase_p)*np.cos(iota)*np.sin(2*psi)))
    cross_der_p = term_p*((2*np.cos(phase_p)*(1+np.cos(iota)**2)*np.sin(2*psi))+
        (4*np.sin(phase_p)*np.cos(iota)*np.cos(2*psi)))

    return plus*(plus_der_p-plus_der_e) + cross*(cross_der_p-cross_der_e)



def cw_delay_toas_der_psi(mc:float, fgw:float, D:float, phi_0:float, psi:float, 
    iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to initial orbital phase.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to initial phase.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    phase_e=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    phase_p=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)

    term_e = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas)**(1/3))
    term_p = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)**(1/3))

    plus_der_e = term_e*((2*np.sin(phase_e)*(1+np.cos(iota)**2)*(np.sin(2*psi)))+
        (-4*np.cos(phase_e)*np.cos(iota)*np.cos(2*psi)))
    cross_der_e = term_e*((-2*np.sin(phase_e)*(1+np.cos(iota)**2)*np.cos(2*psi))+
        (-4*np.cos(phase_e)*np.cos(iota)*np.sin(2*psi)))
    plus_der_p = term_p*((2*np.sin(phase_p)*(1+np.cos(iota)**2)*(np.sin(2*psi)))+
        (-4*np.cos(phase_p)*np.cos(iota)*np.cos(2*psi)))
    cross_der_p = term_p*((-2*np.sin(phase_p)*(1+np.cos(iota)**2)*np.cos(2*psi))+
        (-4*np.cos(phase_p)*np.cos(iota)*np.sin(2*psi)))

    return plus*(plus_der_p-plus_der_e) + cross*(cross_der_p-cross_der_e)



def cw_delay_toas_der_iota(mc:float, fgw:float, D:float, phi_0:float, psi:float, 
    iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to inclination angle of the source.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to inclination angle of the source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    phase_e=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas)-phi_0)
    phase_p=2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)

    term_e = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas)**(1/3))
    term_p = ((G*mc)**(5/3))/(cl**4*D*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)**(1/3))

    plus_der_e = term_e*((2*np.sin(phase_e)*np.cos(2*psi)*np.cos(iota)*np.sin(iota))+
        (2*np.cos(phase_e)*np.sin(2*psi)*np.sin(iota)))
    cross_der_e = term_e*((2*np.sin(phase_e)*np.cos(iota)*np.sin(iota)*np.sin(2*psi))+
        (-2*np.cos(phase_e)*np.sin(iota)*np.cos(2*psi)))
    plus_der_p = term_p*((2*np.sin(phase_p)*np.cos(2*psi)*np.cos(iota)*np.sin(iota))+
        (2*np.cos(phase_p)*np.sin(2*psi)*np.sin(iota)))
    cross_der_p = term_p*((2*np.sin(phase_p)*np.cos(iota)*np.sin(iota)*np.sin(2*psi))+
        (-2*np.cos(phase_p)*np.sin(iota)*np.cos(2*psi)))
    
    return plus*(plus_der_p-plus_der_e) + cross*(cross_der_p-cross_der_e)



def q_func(theta, phi, theta_I, phi_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    return (2*(1+np.dot(omega, p_I)))**(-1)

def q_func_partial_theta(theta, phi, theta_I, phi_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    omega_der_theta = np.array([-np.cos(theta)*np.cos(phi),-np.cos(theta)*np.sin(phi), np.sin(theta)])
    return -1/(2*(1+np.dot(omega, p_I))**2) * np.dot(omega_der_theta, p_I)

def q_func_partial_phi(theta, phi, theta_I, phi_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    omega_der_phi = np.array([np.sin(theta)*np.sin(phi), -np.sin(theta)*np.cos(phi), 0])
    return -1/(2*(1+np.dot(omega, p_I))**2) * np.dot(omega_der_phi, p_I)

def q_func_partial_theta_I(theta, phi, theta_I, phi_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    return -1/(2*(1+np.dot(omega, p_I))**2) * np.dot(omega, p_I_der_theta_I)

def q_func_partial_phi_I(theta, phi, theta_I, phi_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    return -1/(2*(1+np.dot(omega, p_I))**2) * np.dot(omega, p_I_der_phi_I)

def s_func(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return np.dot(m_hat, p_I)**2 - np.dot(n_hat, p_I)**2

def s_func_partial_theta(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    m_hat_der_theta = np.zeros(shape=m_hat.shape)
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    n_hat_der_theta = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return (2*np.dot(m_hat,p_I)*np.dot(m_hat_der_theta,p_I)) - (2*np.dot(n_hat, p_I)*np.dot(n_hat_der_theta, p_I))

def s_func_partial_phi(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    m_hat_der_phi = np.array([-np.cos(phi),-np.sin(phi), 0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    n_hat_der_phi = np.array([np.cos(theta)*np.sin(phi), -np.cos(theta)*np.cos(phi),0])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return (2*np.dot(m_hat,p_I)*np.dot(m_hat_der_phi,p_I)) - (2*np.dot(n_hat, p_I)*np.dot(n_hat_der_phi, p_I))

def s_func_partial_theta_I(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    return (2*np.dot(m_hat,p_I)*np.dot(m_hat,p_I_der_theta_I)) - (2*np.dot(n_hat, p_I)*np.dot(n_hat, p_I_der_theta_I))

def s_func_partial_phi_I(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    return (2*np.dot(m_hat,p_I)*np.dot(m_hat,p_I_der_phi_I)) - (2*np.dot(n_hat, p_I)*np.dot(n_hat, p_I_der_phi_I))

def u_func(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return np.dot(m_hat,p_I)*np.dot(n_hat,p_I)

def u_func_partial_theta(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    m_hat_der_theta = np.zeros(shape=m_hat.shape)
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    n_hat_der_theta = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return (np.dot(m_hat_der_theta,p_I)*np.dot(n_hat,p_I)) + (np.dot(m_hat,p_I)*np.dot(n_hat_der_theta,p_I))

def u_func_partial_phi(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    m_hat_der_phi = np.array([-np.cos(phi),-np.sin(phi), 0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    n_hat_der_phi = np.array([np.cos(theta)*np.sin(phi), -np.cos(theta)*np.cos(phi),0])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    return (np.dot(m_hat_der_phi,p_I)*np.dot(n_hat,p_I)) + (np.dot(m_hat,p_I)*np.dot(n_hat_der_phi,p_I))

def u_func_partial_theta_I(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    return (np.dot(m_hat,p_I_der_theta_I)*np.dot(n_hat,p_I)) + (np.dot(m_hat,p_I)*np.dot(n_hat,p_I_der_theta_I))

def u_func_partial_phi_I(theta, phi, theta_I, phi_I):
    m_hat = np.array([-np.sin(phi), np.cos(phi),0])
    n_hat = np.array([-np.cos(theta)*np.cos(phi), -np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    return (np.dot(m_hat,p_I_der_phi_I)*np.dot(n_hat,p_I)) + (np.dot(m_hat,p_I)*np.dot(n_hat,p_I_der_phi_I))

def v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    return ((G*mc)**(5/3))/(cl**4*D) * freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)**(-1/3)

def v_func_partial_theta(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    omega_der_theta = np.array([-np.cos(theta)*np.cos(phi),-np.cos(theta)*np.sin(phi), np.sin(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    return (
        (32/5)*((G*mc)**(10/3)*L_I)/(cl**(10)*D)*freq_evolve(mc=mc, fgw=fgw,toas=toas-tau_I)**(7/3)* 
        np.dot(omega_der_theta,p_I)
    )

def v_func_partial_phi(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    omega_der_phi = np.array([np.sin(theta)*np.sin(phi), -np.sin(theta)*np.cos(phi), 0])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    return (
        (32/5)*((G*mc)**(10/3)*L_I)/(cl**(10)*D)*freq_evolve(mc=mc, fgw=fgw,toas=toas-tau_I)**(7/3)*
        np.dot(omega_der_phi,p_I)
    )

def v_func_partial_theta_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    return (
        (32/5)*((G*mc)**(10/3)*L_I)/(cl**(10)*D)*freq_evolve(mc=mc, fgw=fgw,toas=toas-tau_I)**(7/3)*
        np.dot(omega,p_I_der_theta_I)
    )

def v_func_partial_phi_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    return (
        (32/5)*((G*mc)**(10/3)*L_I)/(cl**(10)*D)*freq_evolve(mc=mc, fgw=fgw,toas=toas-tau_I)**(7/3)*
        np.dot(omega,p_I_der_phi_I)
    )

def v_func_partial_L_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])   
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    return (
        (32/5)*((G*mc)**(10/3))/(cl**(10)*D)*freq_evolve(mc=mc, fgw=fgw,toas=toas-tau_I)**(7/3)*
        (1+np.dot(omega,p_I))
    ) 

def w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (-np.sin(phase_p)*(1+np.cos(iota)**2)*np.cos(2*psi)) + (-2*np.cos(phase_p)*np.cos(iota)*np.sin(2*psi))

def w_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    omega_der_theta = np.array([-np.cos(theta)*np.cos(phi),-np.cos(theta)*np.sin(phi), np.sin(theta)])

    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega_der_theta,p_I))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_p))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_p)))
    )

def w_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    omega_der_phi = np.array([np.sin(theta)*np.sin(phi), -np.sin(theta)*np.cos(phi), 0])
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega_der_phi,p_I))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_p))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_p)))
    )

def w_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega,p_I_der_theta_I))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_p))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_p)))
    )

def w_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega,p_I_der_phi_I))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_p))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_p)))
    )

def w_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*(1+np.dot(omega, p_I))/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I))*
        ((-(1+np.cos(iota)**2)*np.cos(2*psi)*np.cos(phase_p))+(2*np.cos(iota)*np.sin(2*psi)*np.sin(phase_p)))
    )

def x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (-np.sin(phase_p)*(1+np.cos(iota)**2)*np.sin(2*psi)) + (2*np.cos(phase_p)*np.cos(iota)*np.cos(2*psi))

def x_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    omega_der_theta = np.array([-np.cos(theta)*np.cos(phi),-np.cos(theta)*np.sin(phi), np.sin(theta)])
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega_der_theta,p_I))*
        ((-(1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_p))+(-2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_p)))
    )

def x_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    omega_der_phi = np.array([np.sin(theta)*np.sin(phi), -np.sin(theta)*np.cos(phi), 0])
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega_der_phi,p_I))*
        ((-(1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_p))+(-2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_p)))
    )

def x_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_theta_I = np.array([np.cos(theta_I)*np.cos(phi_I), np.cos(theta_I)*np.sin(phi_I), -np.sin(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega,p_I_der_theta_I))*
        ((-(1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_p))+(-2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_p)))
    )

def x_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    p_I_der_phi_I = np.array([-np.sin(theta_I)*np.sin(phi_I), np.sin(theta_I)*np.cos(phi_I), 0])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*L_I/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)*np.dot(omega,p_I_der_phi_I))*
        ((-(1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_p))+(-2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_p)))
    )

def x_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I):
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    phase_p = 2*(phase_evolve(mc=mc, fgw=fgw, toas=toas-tau_I)-phi_0)
    return (
        (-2*(1+np.dot(omega, p_I))/cl*freq_evolve(mc=mc, fgw=fgw, toas=toas-tau_I))*
        ((-(1+np.cos(iota)**2)*np.sin(2*psi)*np.cos(phase_p))+(-2*np.cos(iota)*np.cos(2*psi)*np.sin(phase_p)))
    )



def cw_delay_toas_der_theta(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, 
        theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to right ascension of source.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    q_val = q_func(theta, phi, theta_I, phi_I)
    q_der_val = q_func_partial_theta(theta, phi, theta_I, phi_I)

    s_val = s_func(theta, phi, theta_I, phi_I)
    s_der_val = s_func_partial_theta(theta, phi, theta_I, phi_I)

    u_val = u_func(theta, phi, theta_I, phi_I)
    u_der_val = u_func_partial_theta(theta, phi, theta_I, phi_I)

    v_val =  v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    v_der_val = v_func_partial_theta(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)

    w_val = w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    w_der_val = w_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    x_val = x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    x_der_val = x_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    plus_res_p_der_theta = (v_der_val*w_val)+(v_val*w_der_val)
    cross_res_p_der_theta = (v_der_val*x_val)+(v_val*x_der_val)

    antenna_plus_der_theta = (q_der_val*s_val)+(q_val*s_der_val)
    antenna_cross_der_theta = 2*((q_der_val*u_val)+(q_val*u_der_val))

    plus_res_e = plus_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_e = cross_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)

    plus_res_p = plus_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_p = cross_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)

    return (
        (antenna_plus_der_theta*(plus_res_p-plus_res_e)) + (plus*plus_res_p_der_theta)+
        (antenna_cross_der_theta*(cross_res_p-cross_res_e)) + (cross*cross_res_p_der_theta)
    )



def cw_delay_toas_der_phi(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float,is_test=False)->np.array:
    """Derivative of the CW induced residuals with respect to right ascension of source.

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    q_val = q_func(theta, phi, theta_I, phi_I)
    q_der_val = q_func_partial_phi(theta, phi, theta_I, phi_I)

    s_val = s_func(theta, phi, theta_I, phi_I)
    s_der_val = s_func_partial_phi(theta, phi, theta_I, phi_I)

    u_val = u_func(theta, phi, theta_I, phi_I)
    u_der_val = u_func_partial_phi(theta, phi, theta_I, phi_I)

    v_val =  v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    v_der_val = v_func_partial_phi(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)

    w_val = w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    w_der_val = w_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    x_val = x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    x_der_val = x_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    plus_res_p_der_phi = (v_der_val*w_val)+(v_val*w_der_val)
    cross_res_p_der_phi = (v_der_val*x_val)+(v_val*x_der_val)

    antenna_plus_der_phi = (q_der_val*s_val)+(q_val*s_der_val)
    antenna_cross_der_phi = 2*((q_der_val*u_val)+(q_val*u_der_val))

    plus_res_e = plus_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_e = cross_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)

    plus_res_p = plus_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_p = cross_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)

    return (
        (antenna_plus_der_phi*(plus_res_p-plus_res_e)) + (plus*plus_res_p_der_phi)+
        (antenna_cross_der_phi*(cross_res_p-cross_res_e)) + (cross*cross_res_p_der_phi)
    )



def cw_delay_toas_der_theta_I(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float,is_test=False)->np.array:
    """Derivative of the CW induced residuals with respect to right ascension of pulsar

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    q_val = q_func(theta, phi, theta_I, phi_I)
    q_der_val = q_func_partial_theta_I(theta, phi, theta_I, phi_I)

    s_val = s_func(theta, phi, theta_I, phi_I)
    s_der_val = s_func_partial_theta_I(theta, phi, theta_I, phi_I)

    u_val = u_func(theta, phi, theta_I, phi_I)
    u_der_val = u_func_partial_theta_I(theta, phi, theta_I, phi_I)

    v_val =  v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    v_der_val = v_func_partial_theta_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)

    w_val = w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    w_der_val = w_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    x_val = x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    x_der_val = x_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    
    
    plus_res_p_der_theta_I = (v_der_val*w_val)+(v_val*w_der_val)
    cross_res_p_der_theta_I = (v_der_val*x_val)+(v_val*x_der_val)

    antenna_plus_der_theta_I = (q_der_val*s_val)+(q_val*s_der_val)
    antenna_cross_der_theta_I = 2*((q_der_val*u_val)+(q_val*u_der_val))
    
    plus_res_e = plus_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_e = cross_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)

    plus_res_p = plus_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_p = cross_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)

    return (
        (antenna_plus_der_theta_I*(plus_res_p-plus_res_e)) + (plus*plus_res_p_der_theta_I) + 
        (antenna_cross_der_theta_I*(cross_res_p-cross_res_e)) + (cross*cross_res_p_der_theta_I)
    )



def cw_delay_toas_der_phi_I(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float,is_test=False)->np.array:
    """Derivative of the CW induced residuals with respect to declination of pulsar

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    q_val = q_func(theta, phi, theta_I, phi_I)
    q_der_val = q_func_partial_phi_I(theta, phi, theta_I, phi_I)

    s_val = s_func(theta, phi, theta_I, phi_I)
    s_der_val = s_func_partial_phi_I(theta, phi, theta_I, phi_I)

    u_val = u_func(theta, phi, theta_I, phi_I)
    u_der_val = u_func_partial_phi_I(theta, phi, theta_I, phi_I)

    v_val =  v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    v_der_val = v_func_partial_phi_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)

    w_val = w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    w_der_val = w_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    x_val = x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    x_der_val = x_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    
    plus_res_p_der_theta_I = (v_der_val*w_val)+(v_val*w_der_val)
    cross_res_p_der_theta_I = (v_der_val*x_val)+(v_val*x_der_val)

    antenna_plus_der_theta_I = (q_der_val*s_val)+(q_val*s_der_val)
    antenna_cross_der_theta_I = 2*((q_der_val*u_val)+(q_val*u_der_val))
    
    plus_res_e = plus_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_e = cross_residual(mc=mc, fgw=fgw, toas=toas, D=D, phi_0=phi_0,psi=psi, iota=iota)

    plus_res_p = plus_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)
    cross_res_p = cross_residual(mc=mc, fgw=fgw, toas=toas-tau_I, D=D, phi_0=phi_0,psi=psi, iota=iota)

    return (
        (antenna_plus_der_theta_I*(plus_res_p-plus_res_e)) + (plus*plus_res_p_der_theta_I) + 
        (antenna_cross_der_theta_I*(cross_res_p-cross_res_e)) + (cross*cross_res_p_der_theta_I)
    )



def cw_delay_toas_der_L_I(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float, L_I:float, phi_I:float, theta_I:float, toas:float,is_test=False)->np.array:
    """Derivative of the CW induced residuals with respect to declination of pulsar

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))

    v_val =  v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    v_der_val = v_func_partial_L_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)

    w_val = w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    w_der_val = w_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    x_val = x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    x_der_val = x_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)

    plus_res_p_der_L_I = (v_der_val*w_val)+(v_val*w_der_val)
    cross_res_p_der_L_I = (v_der_val*x_val)+(v_val*x_der_val)

    return (plus*plus_res_p_der_L_I) + (cross*cross_res_p_der_L_I)



def der_res_plus_D(mc, fgw, toas, D, phi_0, psi, iota):
    return -1/D * plus_residual(mc, fgw, toas, D, phi_0, psi, iota)

def der_res_cross_D(mc, fgw, toas, D, phi_0, psi, iota):
    return -1/D * cross_residual(mc, fgw, toas, D, phi_0, psi, iota)



def cw_delay_toas_der_D(mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, 
                        phi:float, L_I:float, phi_I:float, theta_I:float, toas:float)->np.array:
    """Derivative of the CW induced residuals with respect to declination of pulsar

    Args:
        mc (float): Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 
        L_I (float): Distance to pulsar [m]
        theta_I (float): Right ascension of pulsar [rad]
        phi_I (float): Declination of Pulsar [rad]
        toas (float): Times of arrival of pulsar [s]

    Returns:
        np.array: Derivative of the CW induced residuals with respect to right ascension of source.
    """
    plus, cross =  antenna(theta=theta, phi=phi, theta_I=theta_I, phi_I=phi_I)
    p_I = np.array([np.sin(theta_I)*np.cos(phi_I), np.sin(theta_I)*np.sin(phi_I), np.cos(theta_I)])
    omega = np.array([-np.sin(theta)*np.cos(phi), -np.sin(theta)*np.sin(phi), -np.cos(theta)])
    tau_I = L_I/cl * (1+np.dot(p_I, omega))
    
    return (
        plus*(der_res_plus_D(mc, fgw, toas-tau_I, D, phi_0, psi, iota)-der_res_plus_D(mc, fgw, toas, D, phi_0, psi, iota))+ 
        cross*(der_res_cross_D(mc, fgw, toas-tau_I, D, phi_0, psi, iota)-der_res_cross_D(mc, fgw, toas, D, phi_0, psi, iota))
    )

def fisher_cw(spectra: list[hsen.Spectrum], L_I:float, mc:float, fgw:float, D:float, phi_0:float, 
              psi:float, iota:float, theta:float, phi:float, tref: float | None = None)->np.array:
    """Fisher information matrix for a frequency-evolving plane wave from a SMBHB

    Args:
        psr (hsen.Spectrum): hasasia.Spectrum pulsar object that includes pulsar's RA, DEC, and distance
        L_I (float): Distance to the pulsar [m]
        mc (float):Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 

    Returns:
        np.array: fisher information matrix for a pulsar. Note for PTA fisher matrix, must sum up all pulsar fims.
    """
    if tref is None:
        tref = max(spec.toas.max() for spec in spectra)

    param_names = ('mc', 'fgw', 'phi_0', 'psi', 'iota', 'theta', 'phi', 'D', 'theta_I', 'L_I')
    param_funcs = (cw_delay_toas_der_mc, cw_delay_toas_der_fgw, cw_delay_toas_der_phi_0, cw_delay_toas_der_psi, 
                cw_delay_toas_der_iota, cw_delay_toas_der_theta, cw_delay_toas_der_phi, cw_delay_toas_der_D,
                  cw_delay_toas_der_theta_I, cw_delay_toas_der_L_I)

    fisher = np.zeros(shape=(len(param_funcs),len(param_funcs)), dtype=np.float64)
    
    for spec in spectra:
        t = spec.toas - tref

        pdist = spec.pdist
        if isinstance(pdist, tuple):
            pdist = pdist[0]

        tmm_ders = []
        for func in param_funcs:
            der = func(mc=mc,
                            fgw=fgw,
                            phi_0=phi_0,
                            psi=psi,
                            iota=iota,
                            theta=theta,
                            phi=phi,
                            D=D,
                            theta_I=spec.theta,
                            phi_I=spec.phi,
                            L_I=L_I,
                            toas=t)
            tmm_ders.append(np.matmul(spec.G.T, der))
            

        for i in range(len(param_funcs)):
            for j in range(i,len(param_funcs)):
                entry = np.matmul(tmm_ders[i].T, np.matmul(spec.Kinv, tmm_ders[j]))

                fisher[i, j] += entry

                if i != j:
                    fisher[j,i] += entry

    return fisher
    



def snr_cw_freq_evolve(spectra: list[hsen.Spectrum], L_I:float, mc:float, fgw:float, D:float, phi_0:float, psi:float, iota:float, theta:float, phi:float)->float:
    """Signal-to-noise-ratio squared of an individual pulsar for frequency-evolving plane wave

    Args:
        psr (hsen.Spectrum): hasasia.Spectrum pulsar object that includes pulsar's RA, DEC, and distance
        L_I (float): Distance to the pulsar [m]
        mc (float):Chirp mass of binary in [kg]
        fgw (float): Gravitational wave frequency [Hz]
        D (float): Distance to the CW source [m]
        phi_0 (float): Initial orbital phase of CW [rad]
        psi (float): Polarization angle counter-clockwise from the direction of propagation [rad]
        iota (float): Inclination angle of the binary [rad]
        theta (float): Right ascension of source [rad]
        phi (float): Declination of source [rad] 

    Returns:
        np.array: Signal-to-noise-ratio squared of an individual pulsar. Note if want PTA SNR, just sum up all and take 
        square root of sum
    """
    snr = 0
    for spec in spectra:
        cw_sig = cw_delay_toas(    
            mc=mc,
            fgw=fgw,
            D=D,
            phi_0=phi_0,
            psi=psi,
            iota=iota,
            theta=theta,
            phi=phi,
            #L_I=(spec.pdist[0]*u.kpc).to('m').value,
            L_I=L_I,#spec.pdist.to(u.m).value,   #had to change for simulated one
            phi_I=spec.phi,
            theta_I=spec.theta,
            toas=spec.toas)
        
        tmm_cw_sig = jnp.matmul(spec.G.T,cw_sig) 
        snr += jnp.matmul(tmm_cw_sig.T, jnp.matmul(spec.Kinv, tmm_cw_sig))

    return np.sqrt(snr) 

def fisher_to_cov(fisher: np.array, is_test:bool = False)->np.array:
    fisher_rescale = np.zeros_like(fisher, dtype=np.float64)

    for i in range(fisher.shape[0]):
        for j in range(fisher.shape[1]):
            fisher_rescale[i, j] = fisher[i, j]/np.sqrt(fisher[i, i]*fisher[j, j])


    cov_rescale = jnp.linalg.inv(fisher_rescale)
    cov = np.zeros_like(cov_rescale, dtype=np.float64)

    for i in range(cov_rescale.shape[0]):
        for j in range(fisher.shape[1]):
            cov[i, j] = (cov_rescale[i, j]/np.sqrt(fisher[i, i]*fisher[j, j]))

    if is_test:
        return cov, cov_rescale, fisher_rescale

    else:
        return cov
