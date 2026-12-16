"""Tests for fim_cws.py"""
import numpy as np
import astropy.units as u 
import pickle
from pathlib import Path
import hasasia.sensitivity as hsen
import hasasia.sim as hsim


phi_sim = np.random.uniform(0, 2*np.pi,size=34)
cos_theta = np.random.uniform(-1,1,size=34)
#This ensures a uniform distribution across the sky.
theta_sim = np.arccos(cos_theta)

timespan=[11.4 for ii in range(10)]
timespan.extend([3.0 for ii in range(24)])
freqs = np.logspace(np.log10(5e-10),np.log10(5e-7),500)

A_rn = np.random.uniform(1e-16, 1e-12, size=phi_sim.shape[0])
alphas = np.random.uniform(-3/4, 1, size=phi_sim.shape[0])

psrs = hsim.sim_pta(timespan=timespan,cad=23,sigma=1e-7,
                        phi=phi_sim,theta=theta_sim,
                        A_rn=A_rn,alpha=alphas,freqs=freqs)
spectra = []
for p in psrs:
    sp = hsen.Spectrum(p, freqs=freqs, amp_gw=6.4e-15, gamma_gw=13./3)
    _ = sp.NcalInv
    spectra.append(sp)

spec = spectra[0]

# source sky location
ra_in = (12 + 27/60)*15  #degrees (hours x 15 = degrees)
dec_in = 12 + 43/60      #degrees

# convert sky location from degrees to radians
gwtheta_in = np.pi/2 - dec_in*np.pi/180  #theta = pi/2 - dec
gwphi_in = ra_in*np.pi/180

# parameters related to the strain amplitude
dist_in = 15   #distance in Mpc
fgw_in = 1e-8  #GW frequency in Hz
mc_in = 5e9    #binary chirp mass in solar masses

# angular parameters
inc_in = np.pi/7     #inclination angle of the binary in rad (inc=0 is a face-on binary)
psi_in = +2*np.pi/9     #GW polarization angle in rad
phase0_in = -np.pi/8  #initial orbital phase of the binary in rad

#parameters of the binary converted into proper SI units with pulsar distance fixed to 1 kpc
mc=(mc_in*u.Msun).to('kg').value
fgw=fgw_in 
D=(dist_in*u.Mpc).to('m').value 
phi_0=phase0_in 
psi=psi_in
iota=inc_in
theta=gwtheta_in
phi=gwphi_in
L_I=(1.0*u.kpc).to('m').value
phi_I=spec.phi
theta_I=spec.theta
toas=spec.toas




#threshold at which the numerical derivative would be compared to the analytical version 
thres = 1e-6 
def partial_cent_diff(func, param: float):
    """Five-point stencil numerical first derivative"""
    step = abs(param) * thres
    return (-func(param+2*step) + 8*func(param+step) - 8*func(param-step) + func(param-2*step))/(12*step)



from hasasia.fim_cws import (f_func, f_func_partial_mc, g_func, g_func_partial_mc, 
                    h_func, h_func_partial_mc, j_func, j_func_partial_mc, 
                    cw_delay_toas, cw_delay_toas_der_mc)

def assert_der_close(num, anal, rtol=1e-4, atol_rel=1e-6):
    scale = np.max(np.abs(anal))
    assert scale > 0, "Analytical derivative is identically zero"
    assert np.allclose(num, anal, rtol=rtol, atol=atol_rel * scale)

def test_cw_delay_toas_der_mc():
    fun_f = lambda mcc: f_func(mc=mcc, D=D)
    der_f_num = partial_cent_diff(fun_f, param=mc)
    der_f_anal = f_func_partial_mc(mc=mc, D=D)
    assert_der_close(anal=der_f_anal, num=der_f_num)
    #assert np.isclose(der_f_numerical, der_f_analytical, rtol=thres, atol=thres)

    fun_g = lambda mcc: g_func(mc=mcc, fgw=fgw, toas=toas)
    der_g_num = partial_cent_diff(fun_g, param=mc)
    der_g_anal = g_func_partial_mc(mc=mc, fgw=fgw, toas=toas)
    assert_der_close(anal=der_g_anal, num=der_g_num)
    #assert np.allclose(der_g_numerical, der_g_analytical, rtol=thres, atol=thres)

    fun_h = lambda mcc: h_func(mc=mcc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    der_h_num = partial_cent_diff(fun_h, param=mc)
    der_h_anal = h_func_partial_mc(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    assert_der_close(anal=der_h_anal, num=der_h_num)
    #assert np.allclose(der_h_numerical, der_h_analytical, rtol=thres, atol=thres)
            
    fun_j = lambda mcc: j_func(mc=mcc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)     
    der_j_num = partial_cent_diff(fun_j, param=mc)
    der_j_anal = j_func_partial_mc(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    assert_der_close(anal=der_j_anal, num=der_j_num)
    #assert np.allclose(der_j_numerical, der_j_analytical, rtol=thres, atol=thres)  
            
    fun_cw_delay = lambda mcc: cw_delay_toas(
        mc=mcc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)       
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=mc)        
    der_cw_delay_anal = cw_delay_toas_der_mc(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)  
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)  
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)

  

from hasasia.fim_cws import (k_func, k_func_partial_fgw, l_func, l_func_partial_fgw, 
                    m_func, m_func_partial_fgw, cw_delay_toas, cw_delay_toas_der_fgw)
def test_cw_delay_toas_der_fgw():
    fun_k = lambda fgww: k_func(mc=mc, D=D, fgw=fgww, toas=toas)
    der_k_num = partial_cent_diff(fun_k, param=fgw)
    der_k_anal = k_func_partial_fgw(mc=mc, D=D, fgw=fgw, toas=toas)
    assert_der_close(anal=der_k_anal, num=der_k_num)
    #assert np.allclose(der_k_numerical, der_k_analytical, rtol=thres, atol=thres)

    fun_l = lambda fgww: l_func(mc=mc, fgw=fgww, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    der_l_num = partial_cent_diff(fun_l, param=fgw)
    der_l_anal = l_func_partial_fgw(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    assert_der_close(anal=der_l_anal, num=der_l_num)
    #assert np.allclose(der_l_numerical, der_l_analytical, rtol=thres, atol=thres)   
        
    fun_m = lambda fgww: m_func(mc=mc, fgw=fgww, toas=toas, phi_0=phi_0, iota=iota, psi=psi)
    der_m_num = partial_cent_diff(fun_m, param=fgw)
    der_m_anal = m_func_partial_fgw(mc=mc, fgw=fgw, toas=toas, phi_0=phi_0, iota=iota, psi=psi)    
    assert_der_close(anal=der_m_anal, num=der_m_num)
    #assert np.allclose(der_m_numerical, der_m_analytical, rtol=thres, atol=thres)
        
    fun_cw_delay = lambda fgww: cw_delay_toas(
        mc=mc, fgw=fgww, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)            
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=fgw)
    der_cw_delay_anal = cw_delay_toas_der_fgw(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import cw_delay_toas_der_phi_0
def test_cw_delay_toas_der_phi_0():
    fun_cw_delay = lambda phi_00: cw_delay_toas(
    mc=mc, fgw=fgw, D=D, phi_0=phi_00, psi=psi, iota=iota, theta=theta, phi=phi,
    L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)           
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=phi_0)
    der_cw_delay_anal = cw_delay_toas_der_phi_0(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import cw_delay_toas_der_psi
def test_cw_delay_toas_der_psi():
    fun_cw_delay = lambda psii: cw_delay_toas(
    mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psii, iota=iota, theta=theta, phi=phi,
    L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)         
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=psi)
    der_cw_delay_anal = cw_delay_toas_der_psi(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import cw_delay_toas_der_iota
def test_cw_delay_toas_der_iota():
    fun_cw_delay = lambda iotaa: cw_delay_toas(
    mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iotaa, theta=theta, phi=phi,
    L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)
                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=iota)
    der_cw_delay_anal = cw_delay_toas_der_iota(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)#
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import (q_func, q_func_partial_theta, s_func, s_func_partial_theta, 
    u_func, u_func_partial_theta, v_func, v_func_partial_theta, w_func, w_func_partial_theta, 
    x_func, x_func_partial_theta, cw_delay_toas_der_theta)
def test_cw_delay_toas_der_theta():
    fun_q = lambda thetaa: q_func(thetaa, phi, theta_I, phi_I)
    der_q_num = partial_cent_diff(fun_q, param=theta)
    der_q_anal = q_func_partial_theta(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_q_anal, num=der_q_num)
    #assert np.allclose(der_q_numerical, der_q_analytical, rtol=thres, atol=thres)

    fun_s = lambda thetaa: s_func(thetaa, phi, theta_I, phi_I)
    der_s_num = partial_cent_diff(fun_s, param=theta)
    der_s_anal = s_func_partial_theta(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_s_anal, num=der_s_num)
    #assert np.allclose(der_s_numerical, der_s_analytical, rtol=thres, atol=thres)

    fun_u = lambda thetaa: u_func(thetaa, phi, theta_I, phi_I)
    der_u_num = partial_cent_diff(fun_u, param=theta)
    der_u_anal = u_func_partial_theta(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_u_anal, num=der_u_num)
    #assert np.allclose(der_u_numerical, der_u_analytical, rtol=thres, atol=thres)
   
    fun_v = lambda thetaa: v_func(mc, fgw, toas, thetaa, phi, D, theta_I, phi_I, L_I)
    der_v_num = partial_cent_diff(fun_v, param=theta)
    der_v_anal = v_func_partial_theta(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    assert_der_close(anal=der_v_anal, num=der_v_num)
    #assert np.allclose(der_v_numerical, der_v_analytical, rtol=thres, atol=thres)

    fun_w = lambda thetaa: w_func(mc, fgw, phi_0, psi, iota, toas, thetaa, phi, theta_I, phi_I, L_I)
    der_w_num = partial_cent_diff(fun_w, param=theta)
    der_w_anal = w_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_w_anal, num=der_w_num)
    #assert np.allclose(der_w_numerical, der_w_analytical, rtol=thres, atol=thres)

    fun_x = lambda thetaa: x_func(mc, fgw, phi_0, psi, iota, toas, thetaa, phi, theta_I, phi_I, L_I)
    der_x_num = partial_cent_diff(fun_x, param=theta)
    der_x_anal = x_func_partial_theta(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_x_anal, num=der_x_num)
    #assert np.allclose(der_x_numerical, der_x_analytical, rtol=thres, atol=thres)
    
    fun_cw_delay = lambda thetaa: cw_delay_toas(
        mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=thetaa, phi=phi,
        L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=theta)
    der_cw_delay_anal = cw_delay_toas_der_theta(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)#
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import (q_func_partial_phi, s_func_partial_phi, u_func_partial_phi, v_func_partial_phi,
    w_func_partial_phi, x_func_partial_phi, cw_delay_toas_der_phi)
def test_cw_delay_toas_der_phi():
    fun_q = lambda phii: q_func(theta, phii, theta_I, phi_I)
    der_q_num = partial_cent_diff(fun_q, param=phi)
    der_q_anal = q_func_partial_phi(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_q_anal, num=der_q_num)
    #assert np.allclose(der_q_numerical, der_q_analytical, rtol=thres, atol=thres)

    fun_s = lambda phii: s_func(theta, phii, theta_I, phi_I)
    der_s_num = partial_cent_diff(fun_s, param=phi)
    der_s_anal = s_func_partial_phi(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_s_anal, num=der_s_num)
    #assert np.allclose(der_s_numerical, der_s_analytical, rtol=thres, atol=thres)

    fun_u = lambda phii: u_func(theta, phii, theta_I, phi_I)
    der_u_num = partial_cent_diff(fun_u, param=phi)
    der_u_anal = u_func_partial_phi(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_u_anal, num=der_u_num)
    #assert np.allclose(der_u_numerical, der_u_analytical, rtol=thres, atol=thres)
   
    fun_v = lambda phii: v_func(mc, fgw, toas, theta, phii, D, theta_I, phi_I, L_I)
    der_v_num = partial_cent_diff(fun_v, param=phi)
    der_v_anal = v_func_partial_phi(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    assert_der_close(anal=der_v_anal, num=der_v_num)
    #assert np.allclose(der_v_numerical, der_v_analytical, rtol=thres, atol=thres)

    fun_w = lambda phii: w_func(mc, fgw, phi_0, psi, iota, toas, theta, phii, theta_I, phi_I, L_I)
    der_w_num = partial_cent_diff(fun_w, param=phi)
    der_w_anal = w_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_w_anal, num=der_w_num)
    #assert np.allclose(der_w_numerical, der_w_analytical, rtol=thres, atol=thres)

    fun_x = lambda phii: x_func(mc, fgw, phi_0, psi, iota, toas, theta, phii, theta_I, phi_I, L_I)
    der_x_num = partial_cent_diff(fun_x, param=phi)
    der_x_anal = x_func_partial_phi(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_x_anal, num=der_x_num)
    #assert np.allclose(der_x_numerical, der_x_analytical, rtol=thres, atol=thres)
    
    fun_cw_delay = lambda phii: cw_delay_toas(
        mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phii,
        L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=phi)
    der_cw_delay_anal = cw_delay_toas_der_phi(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import (q_func_partial_theta_I, s_func_partial_theta_I, u_func_partial_theta_I, v_func_partial_theta_I,
    w_func_partial_theta_I, x_func_partial_theta_I, cw_delay_toas_der_theta_I)
def test_cw_delay_toas_der_theta_I():
    fun_q = lambda theta_II: q_func(theta, phi, theta_II, phi_I)
    der_q_num = partial_cent_diff(fun_q, param=theta_I)
    der_q_anal = q_func_partial_theta_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_q_anal, num=der_q_num)
    #assert np.allclose(der_q_numerical, der_q_analytical, rtol=thres, atol=thres)

    fun_s = lambda theta_II: s_func(theta, phi, theta_II, phi_I)
    der_s_num = partial_cent_diff(fun_s, param=theta_I)
    der_s_anal = s_func_partial_theta_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_s_anal, num=der_s_num)
    #assert np.allclose(der_s_numerical, der_s_analytical, rtol=thres, atol=thres)

    fun_u = lambda theta_II: u_func(theta, phi, theta_II, phi_I)
    der_u_num = partial_cent_diff(fun_u, param=theta_I)
    der_u_anal = u_func_partial_theta_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_u_anal, num=der_u_num)
    #assert np.allclose(der_u_numerical, der_u_analytical, rtol=thres, atol=thres)
   
    fun_v = lambda theta_II: v_func(mc, fgw, toas, theta, phi, D, theta_II, phi_I, L_I)
    der_v_num = partial_cent_diff(fun_v, param=theta_I)
    der_v_anal = v_func_partial_theta_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    assert_der_close(anal=der_v_anal, num=der_v_num)
    #assert np.allclose(der_v_numerical, der_v_analytical, rtol=thres, atol=thres)

    fun_w = lambda theta_II: w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_II, phi_I, L_I)
    der_w_num = partial_cent_diff(fun_w, param=theta_I)
    der_w_anal = w_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_w_anal, num=der_w_num)
    #assert np.allclose(der_w_numerical, der_w_analytical, rtol=thres, atol=thres)

    fun_x = lambda theta_II: x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_II, phi_I, L_I)
    der_x_num = partial_cent_diff(fun_x, param=theta_I)
    der_x_anal = x_func_partial_theta_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_x_anal, num=der_x_num)
    #assert np.allclose(der_x_numerical, der_x_analytical, rtol=thres, atol=thres)
    
    fun_cw_delay = lambda theta_II: cw_delay_toas(
        mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, theta_I=theta_II, phi_I=phi_I, toas=toas)                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=theta_I)
    der_cw_delay_anal = cw_delay_toas_der_theta_I(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    # assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import (q_func_partial_phi_I, s_func_partial_phi_I, u_func_partial_phi_I, v_func_partial_phi_I,
    w_func_partial_phi_I, x_func_partial_phi_I, cw_delay_toas_der_phi_I)
def test_cw_delay_toas_der_phi_I():
    fun_q = lambda phi_II: q_func(theta, phi, theta_I, phi_II)
    der_q_num = partial_cent_diff(fun_q, param=phi_I)
    der_q_anal = q_func_partial_phi_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_q_anal, num=der_q_num)
    #assert np.allclose(der_q_numerical, der_q_analytical, rtol=thres, atol=thres)

    fun_s = lambda phi_II: s_func(theta, phi, theta_I, phi_II)
    der_s_num = partial_cent_diff(fun_s, param=phi_I)
    der_s_anal = s_func_partial_phi_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_s_anal, num=der_s_num)
    #assert np.allclose(der_s_numerical, der_s_analytical, rtol=thres, atol=thres)

    fun_u = lambda phi_II: u_func(theta, phi, theta_I, phi_II)
    der_u_num = partial_cent_diff(fun_u, param=phi_I)
    der_u_anal = u_func_partial_phi_I(theta, phi, theta_I, phi_I)
    assert_der_close(anal=der_u_anal, num=der_u_num)
    #assert np.allclose(der_u_numerical, der_u_analytical, rtol=thres, atol=thres)
   
    fun_v = lambda phi_II: v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_II, L_I)
    der_v_num = partial_cent_diff(fun_v, param=phi_I)
    der_v_anal = v_func_partial_phi_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    assert_der_close(anal=der_v_anal, num=der_v_num)
    #assert np.allclose(der_v_numerical, der_v_analytical, rtol=thres, atol=thres)

    fun_w = lambda phi_II: w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_II, L_I)
    der_w_num = partial_cent_diff(fun_w, param=phi_I)
    der_w_anal = w_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_w_anal, num=der_w_num)
    #assert np.allclose(der_w_numerical, der_w_analytical, rtol=thres, atol=thres)

    fun_x = lambda phi_II: x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_II, L_I)
    der_x_num = partial_cent_diff(fun_x, param=phi_I)
    der_x_anal = x_func_partial_phi_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_x_anal, num=der_x_num)
    #assert np.allclose(der_x_numerical, der_x_analytical, rtol=thres, atol=thres)
    
    fun_cw_delay = lambda phi_II: cw_delay_toas(
        mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, theta_I=theta_I, phi_I=phi_II, toas=toas)                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=phi_I)
    der_cw_delay_anal = cw_delay_toas_der_phi_I(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)

    assert np.allclose(cw_delay_toas_der_phi_I(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas), 
        -cw_delay_toas_der_phi(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas), 
        rtol=1e-12, atol=0)


from hasasia.fim_cws import (v_func_partial_L_I, w_func_partial_L_I, x_func_partial_L_I, cw_delay_toas_der_L_I)
def test_cw_delay_toas_der_L_I():
    fun_v = lambda L_II: v_func(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_II)
    der_v_num = partial_cent_diff(fun_v, param=L_I)
    der_v_anal = v_func_partial_L_I(mc, fgw, toas, theta, phi, D, theta_I, phi_I, L_I)
    assert_der_close(anal=der_v_anal, num=der_v_num)
    #assert np.allclose(der_v_numerical, der_v_analytical, rtol=thres, atol=thres)

    fun_w = lambda L_II: w_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_II)
    der_w_num = partial_cent_diff(fun_w, param=L_I)
    der_w_anal = w_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_w_anal, num=der_w_num)
    #assert np.allclose(der_w_numerical, der_w_analytical, rtol=thres, atol=thres)

    fun_x = lambda L_II: x_func(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_II)
    der_x_num = partial_cent_diff(fun_x, param=L_I)
    der_x_anal = x_func_partial_L_I(mc, fgw, phi_0, psi, iota, toas, theta, phi, theta_I, phi_I, L_I)
    assert_der_close(anal=der_x_anal, num=der_x_num)
    #assert np.allclose(der_x_numerical, der_x_analytical, rtol=thres, atol=thres)
    
    fun_cw_delay = lambda L_II: cw_delay_toas(
        mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_II, theta_I=theta_I, phi_I=phi_I, toas=toas)                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=L_I)
    der_cw_delay_anal = cw_delay_toas_der_L_I(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical, der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import (plus_residual, der_res_plus_D, cross_residual, der_res_cross_D, cw_delay_toas_der_D)
def test_cw_delay_toas_der_D():
    fun_plus_residual = lambda DD: plus_residual(mc, fgw, toas, DD, phi_0, psi, iota)
    der_plus_residual_num = partial_cent_diff(fun_plus_residual, param=D)
    der_plus_residual_anal = der_res_plus_D(mc, fgw, toas, D, phi_0, psi, iota)
    assert_der_close(anal=der_plus_residual_anal, num=der_plus_residual_num)
    #assert np.allclose(der_plus_residual_numerical, der_plus_residual_analytical, rtol=thres, atol=thres)

    fun_cross_residual = lambda DD: cross_residual(mc, fgw, toas, DD, phi_0, psi, iota)
    der_cross_residual_num = partial_cent_diff(fun_cross_residual, param=D)
    der_cross_residual_anal = der_res_cross_D(mc, fgw, toas, D, phi_0, psi, iota)
    assert_der_close(anal=der_cross_residual_anal, num=der_cross_residual_num)
    #assert np.allclose(der_cross_residual_numerical, der_cross_residual_analytical, rtol=thres, atol=thres)
   
    fun_cw_delay = lambda DD: cw_delay_toas(
    mc=mc, fgw=fgw, D=DD, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
    L_I=L_I, theta_I=theta_I, phi_I=phi_I, toas=toas)
                    
    der_cw_delay_num = partial_cent_diff(fun_cw_delay, param=D)
    der_cw_delay_anal = cw_delay_toas_der_D(mc=mc, fgw=fgw, D=D,
        phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi,
        L_I=L_I, phi_I=phi_I, theta_I=theta_I, toas=toas)
    assert_der_close(anal=der_cw_delay_anal, num=der_cw_delay_num)
    #assert np.allclose(der_cw_delay_numerical,der_cw_delay_analytical, rtol=thres, atol=thres)



from hasasia.fim_cws import fisher_cw, fisher_to_cov
def test_fisher():
    phi_sim = np.random.uniform(0, 2*np.pi,size=34)
    cos_theta = np.random.uniform(-1,1,size=34)
    #This ensures a uniform distribution across the sky.
    theta_sim = np.arccos(cos_theta)

    timespan=[11.4 for ii in range(10)]
    timespan.extend([3.0 for ii in range(24)])
    freqs = np.logspace(np.log10(5e-10),np.log10(5e-7),500)

    A_rn = np.random.uniform(1e-16, 1e-12, size=phi_sim.shape[0])
    alphas = np.random.uniform(-3/4, 1, size=phi_sim.shape[0])

    psrs = hsim.sim_pta(timespan=timespan,cad=23,sigma=1e-7,
                         phi=phi_sim,theta=theta_sim,
                         A_rn=A_rn,alpha=alphas,freqs=freqs)
    spectra = []
    for p in psrs:
        sp = hsen.Spectrum(p, freqs=freqs, amp_gw=6.4e-15, gamma_gw=13./3)
        sp.Kinv = p.Kinv
        _ = sp.NcalInv
        spectra.append(sp)


    fim = fisher_cw(spectra=spectra,  L_I =L_I, mc=mc, fgw=fgw, D=D, phi_0=phi_0, psi=psi, iota=iota, theta=theta, phi=phi)


    cov, cov_rescale, fisher_rescale = fisher_to_cov(fim, is_test=True)
    assert np.allclose(np.matmul(cov_rescale, fisher_rescale), np.eye(N=cov.shape[0]), rtol=thres, atol=thres)
    assert np.all(np.isfinite(np.diag(cov)))
    assert np.all(np.diag(cov) > 0)
    assert np.all(np.linalg.eigvalsh(cov_rescale) > 0)
    assert np.allclose(cov.T, cov, rtol=thres, atol=0)


    
  
    
  

