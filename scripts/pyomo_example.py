
import numpy as np
from matplotlib import pyplot as plt
import pyomo.environ as pyo

from idaes.core.solvers import get_solver

def main() -> None:

    x = np.linspace(-5, 5, 100)
    fig, ax = plt.subplots(1, 1)

    for i_x in range(-5, 5):
        ax.vlines(x=i_x, ymin=-2, ymax=2, color="grey", alpha=0.3)
    ax.plot(x, np.sin(x-0.5))
    ax.plot(x, 0.25*(x - 1.2)**2)
    ax.set_ylim(-2, 2)

    # TODO write the following problem in pyomo:
    #  min x^3, s.t. sin(x - 0.5) - 0.25 * (x - 1.2)^2 > 0; x is an integer
    m = pyo.ConcreteModel()

    m.x = pyo.Var(domain=pyo.Integers)

    m.obj = pyo.Objective(expr=m.x**3, sense=pyo.minimize)

    m.constraint = pyo.Constraint(
        expr=pyo.sin(m.x - 0.5) - 0.25 * (m.x - 1.2)**2 >= 0
    )

    solver = pyo.SolverFactory('bonmin', executable='/home/todos/.idaes/bin/bonmin')
    result = solver.solve(m, tee=True)

    print(f"x = {pyo.value(m.x)}")
    print(f"obj = {pyo.value(m.obj)}")
    print(f"constraint = {pyo.value(m.constraint.body)}")

    ax.scatter(pyo.value(m.x), 0)
    plt.show()

    pass


if __name__ == "__main__":
    main()