# Dice-in-Cup-Simulation

A rigid body dynamics simulation of a die inside a moving cup, developed as the final project for ME 314: Machine Dynamics (Fall 2026) as part of the Master of Science in Mechanical Engineering program at Northwestern University.

## Project Overview

This project models the translational and rotational motion of a square die inside a square cup with finite wall thickness. Both bodies are free to translate and rotate in the plane, resulting in a system with six degrees of freedom. External oscillating forces are applied to support the cup against gravity and simulate a shaking motion.

The simulation uses Lagrangian mechanics to derive the equations of motion and models collisions between the die and the interior walls of the cup using perfectly elastic, frictionless impact laws.

## Methods and Concepts

- Rigid body transformations and coordinate frames
- Body velocities and inertia matrices
- Parallel axis theorem
- Forced Euler-Lagrange equations
- Mass matrix formulation
- Generalized external forces and body-frame wrenches
- Unilateral contact constraints and constraint Jacobians
- Momentum and energy conservation during impacts
- Fourth-order Runge-Kutta (RK4) numerical integration
- Bisection method for collision detection

## Simulation Results

The simulation successfully models five seconds of motion, including 30 impacts between the die and the cup.

- No wall penetration at any stored simulation state.
- Conservation of energy across each individual impact.
- Maximum impact energy conservation error of approximately 2.66 × 10⁻¹⁵ J.
- Successful visualization of the translational and rotational motion of both rigid bodies.

## Tools and Technologies

- Python
- SymPy
- NumPy
- Matplotlib
- Google Colab

## Author

**Callie Schaffer**

Master of Science in Mechanical Engineering  
Northwestern University  
ME 314: Machine Dynamics | Fall 2026
