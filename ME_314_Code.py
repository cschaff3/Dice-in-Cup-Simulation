import numpy as num
import sympy as sym
import scipy.linalg

#helper functions copied from notebook
import numpy as np
def hat(w,use_sym=True):
    if use_sym:
        what = sym.Matrix([[    0,-w[2], w[1]],
                           [ w[2],    0,-w[0]],
                           [-w[1], w[0],   0]])
    else:
        what = np.array([[    0,-w[2], w[1]],
                         [ w[2],    0,-w[0]],
                         [-w[1], w[0],   0]])
    return what

def unhat(what,use_sym=True):
    if use_sym:
        w = sym.Matrix([what[2,1],what[0,2],what[1,0]])
    else:
        w = np.array([what[2,1],what[0,2],what[1,0]])
    return w

def rot(w,theta,use_sym=True):
    if use_sym:
        rotMat = sym.Matrix(sym.simplify(sym.exp(hat(w,use_sym)*theta)))
        for i in range(rotMat.shape[0]):
            for j in range(rotMat.shape[1]):
                rotMat[i,j] = sym.simplify(rotMat[i,j].rewrite(sym.sin))
                # Simplification made because sympy seems to have
                # issues applying the Euler identity so I force it
                # to recognize it.
    else:
        rotMat = scipy.linalg.expm(hat(w,use_sym)*theta)
    return rotMat

def T(w,th,p,use_sym=True):
    R = rot(w,th,use_sym)
    if use_sym:
        Tmat = sym.Matrix([[R[0,0],R[0,1],R[0,2],p[0]],
                           [R[1,0],R[1,1],R[1,2],p[1]],
                           [R[2,0],R[2,1],R[2,2],p[2]],
                           [     0,     0,     0,   1]])
    else:
        Tmat = np.array([[R[0,0],R[0,1],R[0,2],p[0]],
                         [R[1,0],R[1,1],R[1,2],p[1]],
                         [R[2,0],R[2,1],R[2,2],p[2]],
                         [     0,     0,     0,   1]])
    return Tmat

#additional helper functions from HW7
def inverse(g):
  R=g[:3,:3]
  p=g[:3,3]
  return R.T.row_join(-R.T*p).col_join(sym.Matrix([[0,0,0,1]]))

def body_velocity(g, time):
  B=inverse(g)*g.diff(time)
  v=B[:3,3]
  w=unhat(B[:3,:3])
  return v.col_join(w)

#define physical parameters
t = sym.symbols('t')
#masses
mB, mC = sym.symbols('m_B m_C')
#Geometry
  # LB: outer side length of cup
  # LC: side length of die
  # d: cup wall thickness
LB, LC, d = sym.symbols('L_B L_C d')
grav = sym.symbols('g')
#inner side length of cup
L_inner = LB - 2*d

#define generalized coords

#Cup FRAME B
xB = sym.Function('x_B')(t)
yB = sym.Function('y_B')(t)
thB = sym.Function(r'\theta_B')(t)
#Die FRAME C
xC = sym.Function('x_C')(t)
yC = sym.Function('y_C')(t)
thC = sym.Function(r'\theta_C')(t)

#config vector
q = sym.Matrix([xB,yB,thB,xC,yC,thC])
#time derivatives
qdot = q.diff(t)
qddot = qdot.diff(t)

print('Generalized coordinates:')
display(q)
# print('Generalized velocities:')
# display(qdot)
# print('Generalized accelerations:')
# display(qddot)

#Rigid Body transformations
#axis of rotation
w = sym.Matrix([0,0,1])
#position vectors
p_AB = sym.Matrix([xB,yB,0])
p_AC = sym.Matrix([xC,yC,0])

#from frame B to frame A
g_AB = sym.trigsimp(T(w,thB,p_AB))
#from frame C to frame A
g_AC = sym.trigsimp(T(w,thC,p_AC))
#inverse of gAB
g_BA = sym.trigsimp(inverse(g_AB))
#frame C to frame B
g_BC = sym.trigsimp(g_BA*g_AC)

print('\ng_AB:')
display(g_AB)
print('\ng_AC:')
display(g_AC)
# print('g_BA:')
# display(g_BA)
print('\ng_BC:')
display(g_BC)

#mass and rotational inertia
#total cross-sectional area of cup
AB = LB**2 - L_inner**2

#mass of each wall
m1 = sym.simplify(mB*LB*d/AB)
m2 = sym.simplify(mB*L_inner*d/AB)
m3=m1
m4=m2

#distance from wall center of mass to cup center of mass
r = (LB-d)/2

#rotational inertia of each wall about the cup's center of mass (parallel axis theorem)
I1 = m1*(LB**2 + d**2)/12 + m1*r**2
I2 = m2*(L_inner**2 + d**2)/12 + m2*r**2
I3 = m3*(LB**2 + d**2)/12 + m3*r**2
I4 = m4*(L_inner**2 + d**2)/12 + m4*r**2
#total rotational inertia of cup
IB = sym.simplify(I1+I2+I3+I4)
#rotational inertia of die
IC = mC*LC**2/6

#body inertia matrices
Ibody_B = sym.diag(mB,mB,mB,0,0,IB)
Ibody_C = sym.diag(mC,mC,mC,0,0,IC)

# print('Total mass of cup:')
# display(sym.simplify(m1+m2+m3+m4))
print('\nRotational inertia of cup:')
display(IB)
print('\nRotational inertia of die:')
display(IC)
# print('Body inertia matrix of cup:')
# display(Ibody_B)
# print('Body inertia matrix of die:')
# display(Ibody_C)

#dynamics
#body velocities
#cup
Vb_AB = sym.trigsimp(body_velocity(g_AB,t))
#die
Vb_AC = sym.trigsimp(body_velocity(g_AC,t))

# print('Body velocity of cup:')
# display(Vb_AB)
# print('\nBody velocity of die:')
# display(Vb_AC)

#kinetic energy
#cup
KE_B = sym.simplify((Vb_AB.T*Ibody_B*Vb_AB)[0]/2)
#die
KE_C = sym.simplify((Vb_AC.T*Ibody_C*Vb_AC)[0]/2)
KE = sym.simplify(KE_B+KE_C)

# print("KE of cup:")
# display(KE_B)
# print("KE of die:")
# display(KE_C)
# print("total KE:")
# display(KE)

#potential energy
#height of each bodys center of mass
height_B = g_AB[1,3]
height_C = g_AC[1,3]

#potential energy of cup
V_B = mB*grav*height_B
#potential energy of die
V_C = mC*grav*height_C
#total potential energy
V = sym.simplify(V_B + V_C)

#Lagrangian
L = sym.simplify(KE - V)

# print('Potential energy of cup:')
# display(V_B)
# print('Potential energy of die:')
# display(V_C)
# print('total potential energy:')
# display(V)
print('\nLagrangian:')
display(L)

#generalized external forces
#force magnitudes
F1 = sym.Function('F_1')(t)
F2 = sym.Function('F_2')(t)
#positions of applied forces in frame B
r1 = sym.Matrix([0,-LB/2,0])
r2 = sym.Matrix([-LB/2,0,0])
#applied forces in frame B
F1b = sym.Matrix([0,F1,0])
F2b = sym.Matrix([F2,0,0])

#total force and torque
fB = F1b + F2b
tauB = r1.cross(F1b) + r2.cross(F2b)
#body-frame wrench
Fb_B = fB.col_join(tauB)
#Instantaneous power
P = sym.expand((Vb_AB.T*Fb_B)[0])

#Generalized forces from oscillating body-frame forces
f_ext = sym.simplify(sym.Matrix([P]).jacobian(qdot).T)


print('\nBody frame wrench:')
display(Fb_B)
print('\nInstantaneous power:')
display(P)
print('\nGeneralized external forces:')
display(f_ext)

#Forced Euler Lagrange EQ
#partial derivative of L wrt q
dLdq = sym.Matrix([L]).jacobian(q).T
#partial derivative of L wrt qdot
dLdqdot = sym.Matrix([L]).jacobian(qdot).T
#time derivative
ddLdqdot_dt = dLdqdot.diff(t)

#forced EL eq
el_eqns = sym.Eq(sym.simplify(ddLdqdot_dt - dLdq), f_ext)

print('Forced Euler Lagrange equations:')
display(el_eqns)

#mass matrix and forcing vector
#mass matrix
M = sym.simplify(sym.hessian(KE,qdot))
#moving EL eqs to LHS
E = el_eqns.lhs - el_eqns.rhs
#forcing vector
F = sym.simplify(M*qddot - E)

# print('Mass matrix:')
# display(M)
# print('\nForcing vector:')
# display(F)

#numerical substitution
#physical params
params = {
    mB:50,
    mC:1,
    LB:1,
    LC:0.2,
    d:0.1,
    grav:9.8
}

#Applied force functions
  #supports the combined weight of the cup and die
  #horizontal shaking force: 40*cos(2*t)
  #vertical shaking force: 50*cos(3*t)
  #transform forces from frame A to B with R_AB.T
  #q[2] angular position of cup
force_params = {
    F1: ((mB+mC)*grav + 50*sym.cos(3*t))*sym.cos(q[2])
        - 40*sym.cos(2*t)*sym.sin(q[2]),

    F2: ((mB+mC)*grav + 50*sym.cos(3*t))*sym.sin(q[2])
        + 40*sym.cos(2*t)*sym.cos(q[2])
}

#substitute physical params
M_num = sym.simplify(M.subs(params))
F_num = sym.simplify(F.subs(force_params).subs(params))

#numerical state variables
z = sym.symbols('z0:12')
#dictionary for state variables
sub = {qdot[i]: z[i+6] for i in range(6)}
sub.update({q[i]: z[i] for i in range(6)})
#substitute state vars
M_num = M_num.subs(sub)
F_num = F_num.subs(sub)

#Lambdify
M_func = sym.lambdify([t, *z], M_num, 'numpy')
F_func = sym.lambdify([t, *z], F_num, 'numpy')

# print('\nNumerical mass matrix:')
# display(M_num)

# print('\nNumerical forcing vector:')
# display(F_num)

#numerical dynamics
#first order dynamics
def dyn(t,s):
  #evaluate mass matrix and forcing vector
  M_eval = num.array(M_func(t,*s),dtype=float)
  F_eval = num.array(F_func(t,*s), dtype=float).flatten()
  #solve
  qddot_eval = num.linalg.solve(M_eval,F_eval)
  #return first order state derivative
  return num.concatenate((s[6:12], qddot_eval))

#from HW6
def integrate(f, xt, t, dt):
  k1 = dt * f(t, xt)
  k2 = dt * f(t + dt/2., xt + k1/2.)
  k3 = dt * f(t + dt/2., xt + k2/2.)
  k4 = dt * f(t + dt, xt + k3)

  new_xt = xt + (1/6.) * (k1 + 2*k2 + 2*k3 + k4)
  return new_xt


#impact conditions
#define and transform die vertices
#die vertices in frame C
r1C = sym.Matrix([LC/2,LC/2,0,1])
r2C = sym.Matrix([-LC/2,LC/2,0,1])
r3C = sym.Matrix([-LC/2,-LC/2,0,1])
r4C = sym.Matrix([LC/2,-LC/2,0,1])
#transform vertices into frame B
r1B = sym.simplify(g_BC*r1C)
r2B = sym.simplify(g_BC*r2C)
r3B = sym.simplify(g_BC*r3C)
r4B = sym.simplify(g_BC*r4C)
#store vertices in frame B
vertices_B = [r1B,r2B,r3B,r4B]

#impact conditions
#half of the inner side length
h = L_inner/2
#store impact conditions
phi = []
#impact conditions for each vertex
  # phi > 0: free space
  # phi = 0: contact
  # phi < 0: penetration
for rB in vertices_B:
  #right wall
  phi.append(h - rB[0])
  #left wall
  phi.append(rB[0] + h)
  #top wall
  phi.append(h - rB[1])
  #bottom wall
  phi.append(rB[1] + h)
#convert to symbolic matrix
phi = sym.Matrix(phi)

print('Number of impact conditions:')
print(len(phi))
# print('\nDimensions of phi:')
# print(phi.shape)

#impact gradients
#jacobian of impact conditions
G = sym.simplify(phi.jacobian(q))

print('\nDimensions of G:')
print(G.shape)

#verify impact conditions with numerical values
#substitute numerical params and state vars
phi_num = phi.subs(params).subs(sub)
G_num = G.subs(params).subs(sub)
#lambdify
phi_func = sym.lambdify([*z], phi_num, 'numpy')
G_func = sym.lambdify([*z], G_num, 'numpy')


#impact update equations
#hamiltonian
H = sym.simplify((dLdqdot.T*qdot)[0] - L)
#impact impulse multiplier
lam = sym.symbols('lambda')
#post-impact generalized velocities
qdot_plus = sym.Matrix(sym.symbols('xdot_B_plus ydot_B_plus thetadot_B_plus '
                                    'xdot_C_plus ydot_C_plus thetadot_C_plus'))
#dictionary for post impact velocities
impact_dict = dict(zip(qdot,qdot_plus))
#generalized momentum after impact
dLdqdot_plus = dLdqdot.subs(impact_dict)
#Hamiltonian after impact
H_plus = H.subs(impact_dict)
#example: first impact condition
i = 0
#momentum impact equations
lhs = sym.simplify(dLdqdot_plus - dLdqdot)
rhs = lam*G[i,:].T
#combine
impact_eqns = sym.Eq(
    lhs.col_join(sym.Matrix([H_plus - H])),
    rhs.col_join(sym.Matrix([0]))
)

# print('Hamiltonian:')
# display(H)
# print('\nPost impact generalized velocities:')
# display(qdot_plus)

#Impact update Rule
#general impact condition gradient
Gi = sym.Matrix(1,6,sym.symbols('G1:7'))
#post impact velocity
qdot_impact = qdot + lam*M.inv()*Gi.T
#Hamiltonian conservation after substituting
energy_eqn = sym.Eq(lam*(Gi*qdot)[0] + lam**2/2*(Gi*M.inv()*Gi.T)[0],0)
#impulse multiplier
lam_sol = sym.solve(energy_eqn,lam)
#select nontrivial solution
lam_impact = [sol for sol in lam_sol if sol != 0][0]


#numerical impact update
def impact_update(s,i,t):
  #pre-impact generalized velocities
  qdot_minus = s[6:12]
  #numerical mass matrix
  M_eval = num.array(M_func(t, *s), dtype=float)
  #gradient of active impact condition
  G_eval = num.array(G_func(*s), dtype=float)
  Gi_eval = G_eval[i,:]
  #rate of change of impact condition
  phidot_minus = Gi_eval @ qdot_minus
  #only apply impact if approaching wall
  if phidot_minus >= 0:
    return s.copy(), 0.0

  #Calculate M^(-1)*Gi^T
  Minv_Gi = num.linalg.solve(M_eval, Gi_eval)
  #impact impulse multiplier
  lam_eval = -2*phidot_minus/(Gi_eval @ Minv_Gi)
  #post-impact generalized velocities
  qdot_plus_eval = qdot_minus + lam_eval*Minv_Gi

  #Verify conservation of energy across impact
    #positions are unchanged so potential energy is unchanged -> conservation of KE sufficient
  KE_minus = 0.5*(qdot_minus.T @ M_eval @ qdot_minus)
  KE_plus = 0.5*(qdot_plus_eval.T @ M_eval @ qdot_plus_eval)
  energy_error = num.abs(KE_plus - KE_minus)
  energy_errors.append(energy_error)

  #post impact state
  s_plus = s.copy()
  s_plus[6:12] = qdot_plus_eval
  return s_plus, lam_eval


#Simulation with impacts
def simulate_impacts(dyn, s0, tspan, dt):
  #time and trajectory arrays
  N = int(round((tspan[1] - tspan[0])/dt))
  times = num.linspace(tspan[0], tspan[1], N+1)
  traj = num.zeros((len(s0), N+1))
  traj[:,0] = s0
  #store impact information
  impact_times = []
  impact_indices = []
  #numerical tolerance
  tol = 1e-9
  #simulation loop
  for k in range(N):
    s = traj[:,k].copy()
    t = times[k]
    remaining_dt = times[k+1] - t
    impact_count = 0
    while remaining_dt > tol:
      #advance state with RK4
      s_trial = integrate(dyn,s,t,remaining_dt)
      #evaluate impact conditions
      phi_trial = num.array(phi_func(*s_trial), dtype=float).flatten()
      #check for penetration
      if num.all(phi_trial >= -tol):
        s = s_trial
        remaining_dt = 0.0
      else:
        #find impact using bisection
        dt_low = 0.0
        dt_high = remaining_dt
        while dt_high - dt_low > tol:
          dt_mid = (dt_low + dt_high)/2
          s_mid = integrate(dyn,s,t,dt_mid)
          phi_mid = num.array(phi_func(*s_mid), dtype=float).flatten()
          if num.any(phi_mid < 0):
            dt_high = dt_mid
          else:
            dt_low = dt_mid

        #state right before impact
        dt_impact = dt_low
        s_minus = integrate(dyn, s, t, dt_impact)
        t_impact = t + dt_impact
        #active impact condition
        phi_impact = num.array(phi_func(*s_minus), dtype=float).flatten()
        i = num.argmin(phi_impact)
        #apply impact update
        s_plus, lam_eval = impact_update(s_minus, i, t_impact)
        #check a valid impulse occurred
        if lam_eval <= 0:
          raise RuntimeError('Contact without approaching velocity')
        #store impact info
        impact_times.append(t_impact)
        impact_indices.append(i)
        #update state and remaining time
        s = s_plus
        t = t_impact
        remaining_dt -= dt_impact
        impact_count += 1

        if impact_count > 20:
          raise RuntimeError('Too many impacts in one time step')

    #store state
    traj[:,k+1] = s
  return times, traj, impact_times, impact_indices


#Run the simulation
#initial conditions
s0 = num.array([
    0., 0., 0.,       #cup position and angle
    0., 0.1, 0.2,     #die position and angle
    0., 0., 0.1,      #cup initial velocities
    0., 0., 0.        #die initial velocities
])
tspan=[0,5]
dt = 0.001
#store energy conservation errors at impacts
energy_errors = []
times, traj, impact_times, impact_indices = simulate_impacts(dyn,s0,tspan,dt)

#check impacts conditions
#solve all 16 impact conditions at each time
phi_history = num.zeros((16,len(times)))
for k in range(len(times)):
  phi_history[:,k] = num.array(
      phi_func(*traj[:,k]), dtype=float
  ).flatten()
#minimum impact condition throughout simulation
min_phi = num.min(phi_history)
#check for penetration
tol = 1e-9
print('Minimum impact condition:')
print(min_phi)
print('\nDie stays in cup at all stored states:')
print(num.all(phi_history >= -tol))
print('\nNumber of impacts:')
print(len(impact_times))
# print('\nImpact times:')
# display(num.array(impact_times))

#verify conservation of energy at impacts
energy_tol = 1e-9
print('\nNumber of impacts checked for energy conservation:')
print(len(energy_errors))
print('\nMaximum energy error at impacts:')
print(num.max(energy_errors))
print('\nEnergy conserved at all impacts:')
print(num.all(num.array(energy_errors) <= energy_tol))

#Check absolute motion of cup
# print('\nCup x range:')
# print(num.min(traj[0,:]), num.max(traj[0,:]))
# print('\nCup y range:')
# print(num.min(traj[1,:]), num.max(traj[1,:]))

print('\nCup angular range:')
print(num.min(traj[2,:]), num.max(traj[2,:]))
print('\nFinal cup displacement:')
print(num.linalg.norm(traj[0:2,-1] - traj[0:2,0]))

#animation geometry
#outer boundary of cup in frame B
cup_outer_B = sym.Matrix([
    [LB/2, -LB/2, -LB/2, LB/2, LB/2],
    [LB/2, LB/2, -LB/2, -LB/2, LB/2],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1]
])
#inner boundary of cup in frame B
cup_inner_B = sym.Matrix([
    [h, -h, -h, h, h],
    [h, h, -h, -h, h],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1]
])

#die vertices in frame C
die_C = sym.Matrix.hstack(r1C,r2C,r3C,r4C,r1C)

#transform animation geometry into frame A
#cup boundaries in frame A
cup_outer_A = g_AB*cup_outer_B
cup_inner_A = g_AB*cup_inner_B
#die vertices in frame A
die_A = g_AC*die_C
#substitute numerical params and state variables
cup_outer_num = cup_outer_A.subs(params).subs(sub)
cup_inner_num = cup_inner_A.subs(params).subs(sub)
die_num = die_A.subs(params).subs(sub)
#lambdify geometry
cup_outer_func = sym.lambdify([*z], cup_outer_num, 'numpy')
cup_inner_func = sym.lambdify([*z], cup_inner_num, 'numpy')
die_func = sym.lambdify([*z], die_num, 'numpy')

def animate_dice_in_cup(xtraj,T):
    """
    Function to generate web-based animation of dice in a cup
    Parameters:
    ================================================
    xtraj:
        trajectory containing positions, angles, and velocities
    T:
        length/seconds of animation duration

    Returns: None
    """

    ################################
    # Imports required for animation.
    from plotly.offline import init_notebook_mode, iplot
    from IPython.display import display, HTML


    #######################
    # Browser configuration.
    def configure_plotly_browser_state():
        import IPython
        display(IPython.core.display.HTML('''
            <script src="/static/components/requirejs/require.js"></script>
            <script>
              requirejs.config({
                paths: {
                  base: '/static/base',
                  plotly: 'https://cdn.plot.ly/plotly-1.5.1.min.js?noext',
                },
              });
            </script>
            '''))
    configure_plotly_browser_state()
    init_notebook_mode(connected=False)

    ###############################################
    # Getting data from simulated trajectories.
    time_traj = times[::20]
    xtraj = xtraj[:,::20]
    xB_traj = xtraj[0,:]
    yB_traj = xtraj[1,:]

    N=len(xB_traj)

    #arrays to store the vertices at every time step
    cup_outer = num.zeros((2,5,N))
    cup_inner = num.zeros((2,5,N))
    die = num.zeros((2,5,N))

    #arrays to store centers of mass
    cup_center = num.zeros((2,N))
    die_center = num.zeros((2,N))

    for i in range(N):
        #Find the vertices in world frame A
        #only keep the x and y coords
        cup_outer[:,:,i] = cup_outer_func(*xtraj[:,i])[0:2,:]
        cup_inner[:,:,i] = cup_inner_func(*xtraj[:,i])[0:2,:]
        die[:,:,i] = die_func(*xtraj[:,i])[0:2,:]

        #centers of mass in the fixed world frame A
        cup_center[:,i] = xtraj[0:2,i]
        die_center[:,i] = xtraj[3:5,i]

    ####################################
    # Using these to specify axis limits.
    xm = num.min(cup_outer[0,:,:]) - 0.3
    xM = num.max(cup_outer[0,:,:]) + 0.3
    ym = num.min(cup_outer[1,:,:]) - 0.3
    yM = num.max(cup_outer[1,:,:]) + 0.3

    ##################################
    #Animation colors
    cup_outline = '#4E2A84'
    cup_fill = '#C4B5E0'

    die_outline = '#B45309'
    die_fill = '#FBBF24'

    background = '#F8FAFC'
    grid_color = '#E2E8F0'

    ###########################
    # Number of Impacts
    impact_count = num.searchsorted(
        num.array(impact_times), time_traj, side='right'
    )

    ###########################
    #Define animation data at each frame
    def frame_data(k):
      return [
          #Outer cup boundary
          dict(name='Cup',
               x=cup_outer[0,:,k],
               y=cup_outer[1,:,k],
               mode='lines',
               line=dict(color=cup_outline,width=3),
               fill='toself',
               fillcolor=cup_fill
               ),
          #Inner cup boundary
          dict(name='Inner Cup Boundary',
               x=cup_inner[0,:,k],
               y=cup_inner[1,:,k],
               mode='lines',
               line=dict(color=cup_outline,width=3),
               fill='toself',
               fillcolor=background,
               showlegend=False
               ),
          #Die
          dict(name='Die',
               x=die[0,:,k],
               y=die[1,:,k],
               mode='lines',
               line=dict(color=die_outline,width=3),
               fill='toself',
               fillcolor=die_fill
               ),
          #Center of mass of cup
          dict(name='Cup COM',
               x=[cup_center[0,k]],
               y=[cup_center[1,k]],
               mode='markers',
               marker=dict(color=cup_outline,size=7,
               symbol='cross')
               ),
          #Center of mass of die
          dict(name='Die COM',
               x=[die_center[0,k]],
               y=[die_center[1,k]],
               mode='markers',
               marker=dict(color=die_outline,size=6)
               ),
          #Live Simulation time and impact count
          dict(x=[-1.8],
               y=[1.10],
               mode='text',
               text=[
                   f'Time: {time_traj[k]:.2f} s'
                   f'<br>Impacts: {impact_count[k]}'
               ],
               textposition='bottom right',
               textfont=dict(
                   size=14,
                   color=cup_outline
               ),
               showlegend=False,
               hoverinfo='skip'
               )
      ]
    ###########################
    # Initial animation data
    data=frame_data(0)

    ################################
    # Preparing simulation layout.
    ##Time between animation frames in milliseconds
    duration=1000*T/(N-1)
    # Title and axis ranges are here.
    layout=dict(autosize=False, width=850, height=500,
                paper_bgcolor='white',
                plot_bgcolor=background,
                font=dict(
                    family='Arial',
                    size=13,
                    color='#334155'
                ),
                xaxis=dict(title='x_A (m)',
                           range=[xm, xM],
                           autorange=False,
                           zeroline=False,
                           tickmode='auto',
                           nticks=6,
                           gridcolor=grid_color),
                yaxis=dict(title='y_A (m)',
                           range=[ym, yM],
                           autorange=False,
                           zeroline=False,
                           scaleanchor = "x",
                           tickmode='auto',
                           nticks=6,
                           gridcolor=grid_color),
                title=dict(text='Dice in a Cup Simulation',
                           x=0.5,
                           font=dict(size=28,color=cup_outline)),
                hovermode='closest',
                updatemenus= [{'type': 'buttons',
                               'buttons': [{'label': 'Play','method': 'animate',
                                            'args': [None, {'frame': {'duration': duration, 'redraw': True},
                                                            'transition':{'duration':0},
                                                            'fromcurrent':True}]},
                                           {'args': [[None],
                                            {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate',
                                            'transition': {'duration': 0}}],'label': 'Pause','method': 'animate'}
                                          ]
                              }]
               )

    ########################################
    # Defining the frames of the simulation.
    #showing the cup and die at each simulation state
    frames=[]
    for k in range(N):
      frames.append(
          dict(
              name=str(k),
              data=frame_data(k)
          )
      )

    #######################################
    # Putting it all together and plotting.
    figure1=dict(data=data, layout=layout, frames=frames)
    iplot(figure1)

#Graph of Cup's Angular Velocity During Impacts
import matplotlib.pyplot as plt

plt.figure(figsize=(10,4))

#angular velocity of cup
plt.plot(times, traj[8,:], color='#4E2A84', linewidth=2, label='Cup angular velocity')

#each impact time
for ti in impact_times:
  plt.axvline(ti,color='gray', linestyle='--', alpha=0.4)

plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.title('Cup Angular Velocity During Impacts')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
