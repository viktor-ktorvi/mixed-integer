import warnings

import grid2op
import numpy as np
import pandas as pd
import pyomo.environ as pyo
from grid2op.Environment import Environment
from grid2op.Observation import BaseObservation

from pandapower import pandapowerNet

from scripts.minlp import get_gen_ids_at_sub, get_load_ids_at_sub, get_line_or_ids_at_sub, get_line_ex_ids_at_sub
from src.power_flow.validate_equations import calc_admittances, get_bus_subid, get_bus_busbar_number, get_buses_at_sub
from src.utils.grid2op import get_empty_action_dict, set_line_buses, set_load_buses, set_gen_buses
from numpy.typing import NDArray


# TODO class MINLP
#  jednacine protok snage (load, gen, shunt, from, to)
#  nejednacine za struju
#  sta su promenljive, a sta nisu? Valja zaviriti u PPC da se neke stvari potvrde
#  mozemo zabraniti da bude samo jedan element na sabirnici

class PyomoMINLP:
    n_sub: int
    n_bus: int
    n_gen: int
    n_load: int
    n_line: int

    m: pyo.ConcreteModel
    Yff: NDArray[np.float64]
    Yft: NDArray[np.float64]
    Ytf: NDArray[np.float64]
    Ytt: NDArray[np.float64]
    baseMVA: float

    env: Environment
    net: pandapowerNet
    obs: BaseObservation

    utilization_threshold: float
    def __init__(self, env: Environment, obs: BaseObservation, utilization_threshold: float):

        self.env = env
        self.net =  self.env.backend._grid
        self.obs = obs

        self.utilization_threshold = utilization_threshold

        self.baseMVA =  self.net.sn_mva
        self.Yff, self.Yft, self.Ytf, self.Ytt = calc_admittances( self.env,  self.net)

        self.n_sub =  self.env.n_sub
        self.n_bus = 2 * self.n_sub
        self.n_gen =  self.env.n_gen
        self.n_load =  self.env.n_load
        self.n_line =  self.env.n_line

        self.m = pyo.ConcreteModel()

        self.m.obj = pyo.Objective(expr=0, sense=pyo.minimize)

        self.m.idx_bus = pyo.Set(initialize=range(self.n_bus))
        self.m.idx_gen = pyo.Set(initialize=range(self.n_gen))
        self.m.idx_load = pyo.Set(initialize=range(self.n_load))
        self.m.idx_line = pyo.Set(initialize=range(self.n_line))

        self.m.Vm    = pyo.Var(self.m.idx_bus, bounds=(0.5, 1.5), initialize=1.0)
        self.m.theta = pyo.Var(self.m.idx_bus, bounds=(-np.pi, np.pi), initialize=0.0)
        self.m.Pg    = pyo.Var(self.m.idx_gen, initialize=0.0)
        self.m.Qg    = pyo.Var(self.m.idx_gen, initialize=0.0)

        # binary/integer
        self.m.a_gen  = pyo.Var(self.m.idx_gen,  domain=pyo.Binary)
        self.m.a_load = pyo.Var(self.m.idx_load, domain=pyo.Binary)
        self.m.a_or = pyo.Var(self.m.idx_line, domain=pyo.Binary)
        self.m.a_ex = pyo.Var(self.m.idx_line, domain=pyo.Binary)


        self.M_vm = 0.5
        self.M_th = np.pi

        self.line_f_indices = set()
        self.utilizations = {}

    def add_power_flow_equations(self):
        for bus_id in range(2 * self.n_sub):
            sub_id = get_bus_subid(bus_id, n_sub=self.n_sub)  # sub_id [0, n_sub - 1]
            busbar = get_bus_busbar_number(bus_id, n_sub=self.n_sub)



            # ── Generators ────────────────────────────────────────────────────────
            gen_ids = get_gen_ids_at_sub(sub_id, self.env)
            if busbar == 1:
                Pg_bus = sum(self.m.Pg[g] * (1 - self.m.a_gen[g]) for g in gen_ids)
                Qg_bus = sum(self.m.Qg[g] * (1 - self.m.a_gen[g]) for g in gen_ids)
            else:
                Pg_bus = sum(self.m.Pg[g] * self.m.a_gen[g] for g in gen_ids)
                Qg_bus = sum(self.m.Qg[g] * self.m.a_gen[g] for g in gen_ids)

            # ── Loads ────────────────────────────────────────────────────────
            P_load = self.obs.load_p / self.baseMVA
            Q_load = self.obs.load_q / self.baseMVA
            load_ids = np.argwhere(sub_id == self.env.load_to_subid).flatten()

            if busbar == 1:
                Pl_bus = sum(P_load[load_id] * (1 - self.m.a_load[load_id]) for load_id in load_ids)
                Ql_bus = sum(Q_load[load_id] * (1 - self.m.a_load[load_id]) for load_id in load_ids)
            else:
                Pl_bus = sum(P_load[load_id] * self.m.a_load[load_id] for load_id in load_ids)
                Ql_bus = sum(Q_load[load_id] * self.m.a_load[load_id] for load_id in load_ids)

            # ── Shunts ────────────────────────────────────────────────────────
            shunt_ids = np.argwhere(self.net.shunt["bus"] == bus_id).flatten()
            g_sh = (
                self.net.shunt["p_mw"] * self.net.shunt["step"] / self.baseMVA * self.net.shunt["in_service"]
            ).values
            b_sh = (
                self.net.shunt["q_mvar"] * self.net.shunt["step"] / self.baseMVA * self.net.shunt["in_service"]
            ).values

            Psh = sum(self.m.Vm[bus_id] ** 2 * g_sh[s] for s in shunt_ids)
            Qsh = sum(self.m.Vm[bus_id] ** 2 * (-b_sh[s]) for s in shunt_ids)


            # ── Lines (from) ────────────────────────────────────────────────────────

            Pf_total = 0
            Qf_total = 0
            line_f_ids = np.argwhere(sub_id == self.obs.line_or_to_subid).flatten()

            for line_idx in line_f_ids:
                to_sub_id = self.obs.line_ex_to_subid[line_idx]
                to_buses = get_buses_at_sub(to_sub_id, self.n_sub)  # [bus_t1, bus_t2]

                Yff_r = self.Yff[line_idx].real
                Yff_i = self.Yff[line_idx].imag
                Yft_r = self.Yft[line_idx].real
                Yft_i = self.Yft[line_idx].imag

                a_f = self.m.a_or[line_idx]
                a_t = self.m.a_ex[line_idx]

                Vm_f = self.m.Vm[bus_id]
                theta_f = self.m.theta[bus_id]

                Vm_t1 = self.m.Vm[to_buses[0]]
                theta_t1 = self.m.theta[to_buses[0]]

                Vm_t2 = self.m.Vm[to_buses[1]]
                theta_t2 = self.m.theta[to_buses[1]]

                # fmt: off
                if busbar == 1:
                    Pf_line = Vm_f*(1 - a_f)*(Vm_f*(1 - a_f)*(-Yff_i*pyo.sin(theta_f) + Yff_r*pyo.cos(theta_f))*pyo.cos(theta_f) - Vm_f*(1 - a_f)*(-Yff_i*pyo.cos(theta_f) - Yff_r*pyo.sin(theta_f))*pyo.sin(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.sin(theta_t1) + Vm_t1*Yft_r*(1 - a_t)*pyo.cos(theta_t1) - Vm_t2*Yft_i*a_t*pyo.sin(theta_t2) + Vm_t2*Yft_r*a_t*pyo.cos(theta_t2))*pyo.cos(theta_f) - (-Vm_t1*Yft_i*(1 - a_t)*pyo.cos(theta_t1) - Vm_t1*Yft_r*(1 - a_t)*pyo.sin(theta_t1) - Vm_t2*Yft_i*a_t*pyo.cos(theta_t2) - Vm_t2*Yft_r*a_t*pyo.sin(theta_t2))*pyo.sin(theta_f))  # noqa: E226
                    Qf_line = Vm_f*(1 - a_f)*(Vm_f*(1 - a_f)*(-Yff_i*pyo.sin(theta_f) + Yff_r*pyo.cos(theta_f))*pyo.sin(theta_f) + Vm_f*(1 - a_f)*(-Yff_i*pyo.cos(theta_f) - Yff_r*pyo.sin(theta_f))*pyo.cos(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.sin(theta_t1) + Vm_t1*Yft_r*(1 - a_t)*pyo.cos(theta_t1) - Vm_t2*Yft_i*a_t*pyo.sin(theta_t2) + Vm_t2*Yft_r*a_t*pyo.cos(theta_t2))*pyo.sin(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.cos(theta_t1) - Vm_t1*Yft_r*(1 - a_t)*pyo.sin(theta_t1) - Vm_t2*Yft_i*a_t*pyo.cos(theta_t2) - Vm_t2*Yft_r*a_t*pyo.sin(theta_t2))*pyo.cos(theta_f))  # noqa: E226
                else:
                    Pf_line = Vm_f*a_f*(Vm_f*a_f*(-Yff_i*pyo.sin(theta_f) + Yff_r*pyo.cos(theta_f))*pyo.cos(theta_f) - Vm_f*a_f*(-Yff_i*pyo.cos(theta_f) - Yff_r*pyo.sin(theta_f))*pyo.sin(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.sin(theta_t1) + Vm_t1*Yft_r*(1 - a_t)*pyo.cos(theta_t1) - Vm_t2*Yft_i*a_t*pyo.sin(theta_t2) + Vm_t2*Yft_r*a_t*pyo.cos(theta_t2))*pyo.cos(theta_f) - (-Vm_t1*Yft_i*(1 - a_t)*pyo.cos(theta_t1) - Vm_t1*Yft_r*(1 - a_t)*pyo.sin(theta_t1) - Vm_t2*Yft_i*a_t*pyo.cos(theta_t2) - Vm_t2*Yft_r*a_t*pyo.sin(theta_t2))*pyo.sin(theta_f))  # noqa: E226
                    Qf_line = Vm_f*a_f*(Vm_f*a_f*(-Yff_i*pyo.sin(theta_f) + Yff_r*pyo.cos(theta_f))*pyo.sin(theta_f) + Vm_f*a_f*(-Yff_i*pyo.cos(theta_f) - Yff_r*pyo.sin(theta_f))*pyo.cos(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.sin(theta_t1) + Vm_t1*Yft_r*(1 - a_t)*pyo.cos(theta_t1) - Vm_t2*Yft_i*a_t*pyo.sin(theta_t2) + Vm_t2*Yft_r*a_t*pyo.cos(theta_t2))*pyo.sin(theta_f) + (-Vm_t1*Yft_i*(1 - a_t)*pyo.cos(theta_t1) - Vm_t1*Yft_r*(1 - a_t)*pyo.sin(theta_t1) - Vm_t2*Yft_i*a_t*pyo.cos(theta_t2) - Vm_t2*Yft_r*a_t*pyo.sin(theta_t2))*pyo.cos(theta_f))  # noqa: E226
                # fmt: on

                Pf_total = Pf_total + Pf_line
                Qf_total = Qf_total + Qf_line


                if (bus_id, line_idx) not in self.line_f_indices:
                    self.line_f_indices.add((bus_id, line_idx))

                    eps = 1e-6
                    S_MVA = pyo.sqrt(Pf_line**2 + Qf_line**2 + eps) * self.baseMVA
                    vn_bus_kv = self.net.bus.loc[bus_id].vn_kv
                    If_A = S_MVA * 1e6 / (pyo.sqrt(3) * vn_bus_kv * Vm_f * 1e3)

                    utilization = If_A / self.obs.thermal_limit[line_idx]
                    self.utilizations[(bus_id, line_idx)] = utilization

                    self.m.add_component(
                        f'util_limit_{bus_id}_{line_idx}',
                        pyo.Constraint(expr=utilization <= self.utilization_threshold)
                    )


            # ── Lines (to) ───────────────────────────────────────────────────
            Pt_total = 0
            Qt_total = 0
            line_t_ids = np.argwhere(sub_id == self.obs.line_ex_to_subid).flatten()

            for line_idx in line_t_ids:
                from_sub_id = self.obs.line_or_to_subid[line_idx]
                from_buses = get_buses_at_sub(from_sub_id, self.n_sub)

                Ytf_r = self.Ytf[line_idx].real
                Ytf_i = self.Ytf[line_idx].imag
                Ytt_r = self.Ytt[line_idx].real
                Ytt_i = self.Ytt[line_idx].imag

                a_t = self.m.a_ex[line_idx]
                a_f = self.m.a_or[line_idx]

                Vm_t = self.m.Vm[bus_id]
                theta_t = self.m.theta[bus_id]

                Vm_f1 = self.m.Vm[from_buses[0]]
                theta_f1 = self.m.theta[from_buses[0]]

                Vm_f2 = self.m.Vm[from_buses[1]]
                theta_f2 = self.m.theta[from_buses[1]]

                # fmt: off
                if busbar == 1:
                    Pt_line = Vm_t*(1 - a_t)*(Vm_t*(1 - a_t)*(-Ytt_i*pyo.sin(theta_t) + Ytt_r*pyo.cos(theta_t))*pyo.cos(theta_t) - Vm_t*(1 - a_t)*(-Ytt_i*pyo.cos(theta_t) - Ytt_r*pyo.sin(theta_t))*pyo.sin(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.sin(theta_f1) + Vm_f1*Ytf_r*(1 - a_f)*pyo.cos(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.sin(theta_f2) + Vm_f2*Ytf_r*a_f*pyo.cos(theta_f2))*pyo.cos(theta_t) - (-Vm_f1*Ytf_i*(1 - a_f)*pyo.cos(theta_f1) - Vm_f1*Ytf_r*(1 - a_f)*pyo.sin(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.cos(theta_f2) - Vm_f2*Ytf_r*a_f*pyo.sin(theta_f2))*pyo.sin(theta_t))  # noqa: E226
                    Qt_line = Vm_t*(1 - a_t)*(Vm_t*(1 - a_t)*(-Ytt_i*pyo.sin(theta_t) + Ytt_r*pyo.cos(theta_t))*pyo.sin(theta_t) + Vm_t*(1 - a_t)*(-Ytt_i*pyo.cos(theta_t) - Ytt_r*pyo.sin(theta_t))*pyo.cos(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.sin(theta_f1) + Vm_f1*Ytf_r*(1 - a_f)*pyo.cos(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.sin(theta_f2) + Vm_f2*Ytf_r*a_f*pyo.cos(theta_f2))*pyo.sin(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.cos(theta_f1) - Vm_f1*Ytf_r*(1 - a_f)*pyo.sin(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.cos(theta_f2) - Vm_f2*Ytf_r*a_f*pyo.sin(theta_f2))*pyo.cos(theta_t))  # noqa: E226
                else:
                    Pt_line = Vm_t*a_t*(Vm_t*a_t*(-Ytt_i*pyo.sin(theta_t) + Ytt_r*pyo.cos(theta_t))*pyo.cos(theta_t) - Vm_t*a_t*(-Ytt_i*pyo.cos(theta_t) - Ytt_r*pyo.sin(theta_t))*pyo.sin(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.sin(theta_f1) + Vm_f1*Ytf_r*(1 - a_f)*pyo.cos(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.sin(theta_f2) + Vm_f2*Ytf_r*a_f*pyo.cos(theta_f2))*pyo.cos(theta_t) - (-Vm_f1*Ytf_i*(1 - a_f)*pyo.cos(theta_f1) - Vm_f1*Ytf_r*(1 - a_f)*pyo.sin(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.cos(theta_f2) - Vm_f2*Ytf_r*a_f*pyo.sin(theta_f2))*pyo.sin(theta_t))  # noqa: E226
                    Qt_line = Vm_t*a_t*(Vm_t*a_t*(-Ytt_i*pyo.sin(theta_t) + Ytt_r*pyo.cos(theta_t))*pyo.sin(theta_t) + Vm_t*a_t*(-Ytt_i*pyo.cos(theta_t) - Ytt_r*pyo.sin(theta_t))*pyo.cos(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.sin(theta_f1) + Vm_f1*Ytf_r*(1 - a_f)*pyo.cos(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.sin(theta_f2) + Vm_f2*Ytf_r*a_f*pyo.cos(theta_f2))*pyo.sin(theta_t) + (-Vm_f1*Ytf_i*(1 - a_f)*pyo.cos(theta_f1) - Vm_f1*Ytf_r*(1 - a_f)*pyo.sin(theta_f1) - Vm_f2*Ytf_i*a_f*pyo.cos(theta_f2) - Vm_f2*Ytf_r*a_f*pyo.sin(theta_f2))*pyo.cos(theta_t))  # noqa: E226
                # fmt: on

                Pt_total = Pt_total + Pt_line
                Qt_total = Qt_total + Qt_line

            P_res = Pg_bus - Pl_bus + Psh - Pf_total - Pt_total
            Q_res = Qg_bus - Ql_bus + Qsh - Qf_total - Qt_total


            self.m.add_component(
                f'P_balance_{bus_id}',
                pyo.Constraint(expr=P_res == 0)
            )
            self.m.add_component(
                f'Q_balance_{bus_id}',
                pyo.Constraint(expr=Q_res == 0)
            )

    def add_bus_type_constraints(self):
        for bus_id in range(self.n_bus):
            sub_id = get_bus_subid(bus_id, n_sub=self.n_sub)
            busbar = get_bus_busbar_number(bus_id, n_sub=self.n_sub)

            gen_ids = get_gen_ids_at_sub(sub_id, self.env)

            if len(gen_ids) > 0:
                Vm_res = self.net.res_gen.vm_pu[gen_ids[0]]
                theta_res = np.deg2rad(self.net.res_gen.va_degree[gen_ids[0]])

            if any(self.net.gen.slack[gen_ids]):
                if len(gen_ids) != 1:
                    raise RuntimeError("Expected one generator on slack substation.")

                slack_gen_id = gen_ids[0]

                # Fix slack dispatch — grid2op controls this
                self.m.Pg[slack_gen_id].fix(self.net.res_gen.p_mw[slack_gen_id] / self.baseMVA)
                self.m.Qg[slack_gen_id].fix(self.net.res_gen.q_mvar[slack_gen_id] / self.baseMVA)

                if busbar == 1:
                    a_gs = self.m.a_gen[slack_gen_id]
                else:
                    a_gs = 1 - self.m.a_gen[slack_gen_id]


                self.m.add_component(f'Vm_slack_lo_{bus_id}',
                    pyo.Constraint(expr=self.m.Vm[bus_id] >= Vm_res - self.M_vm * a_gs))
                self.m.add_component(f'Vm_slack_hi_{bus_id}',
                    pyo.Constraint(expr=self.m.Vm[bus_id] <= Vm_res + self.M_vm * a_gs))
                self.m.add_component(f'theta_slack_lo_{bus_id}',
                    pyo.Constraint(expr=self.m.theta[bus_id] >= theta_res - self.M_th * a_gs))
                self.m.add_component(f'theta_slack_hi_{bus_id}',
                    pyo.Constraint(expr=self.m.theta[bus_id] <= theta_res + self.M_th * a_gs))

                continue

            if len(gen_ids) > 0:
                # Fix both Pg and Qg — grid2op controls dispatch
                for g in gen_ids:
                    self.m.Pg[g].fix(self.net.res_gen.p_mw[g] / self.baseMVA)


                # a_g = 1 if generator is on this busbar, 0 otherwise
                if busbar == 1:
                    a_g = [self.m.a_gen[g] for g in gen_ids]
                else:
                    a_g = [1 - self.m.a_gen[g] for g in gen_ids]

                # z = 0 if at least one generator on this busbar (PV), z = 1 if none (PQ)
                z = pyo.Var(domain=pyo.Binary)
                self.m.add_component(f'z_{bus_id}', z)

                for i, a_gi in enumerate(a_g):
                    self.m.add_component(f'z_le_{bus_id}_{i}',
                        pyo.Constraint(expr=z <= a_gi))

                n_g = len(a_g)
                self.m.add_component(f'z_ge_{bus_id}',
                    pyo.Constraint(expr=z >= sum(a_g) - (n_g - 1)))

                self.m.add_component(f'Vm_pv_lo_{bus_id}',
                    pyo.Constraint(expr=self.m.Vm[bus_id] >= Vm_res - self.M_vm * z))
                self.m.add_component(f'Vm_pv_hi_{bus_id}',
                    pyo.Constraint(expr=self.m.Vm[bus_id] <= Vm_res + self.M_vm * z))

    def get_action_dict(self, obs: BaseObservation) -> dict:
        action_dict = get_empty_action_dict()

        gen_ids = []
        gen_bus_ids = []
        for i in range(self.n_gen):
            problem_a_gen = int(round(pyo.value(self.m.a_gen[i]))) + 1
            if problem_a_gen != obs.gen_bus[i]:
                gen_ids.append(i)
                gen_bus_ids.append(problem_a_gen)

        action_dict = set_gen_buses(gen_ids=gen_ids, bus_ids=gen_bus_ids, action_dict=action_dict)

        load_ids = []
        load_bus_ids = []
        for i in range(self.n_load):
            problem_a_load = int(round(pyo.value(self.m.a_load[i]))) + 1
            if problem_a_load != obs.load_bus[i]:
                load_ids.append(i)
                load_bus_ids.append(problem_a_load)

        action_dict = set_load_buses(load_ids=load_ids, bus_ids=load_bus_ids, action_dict=action_dict)

        line_ids = []
        line_sub_ids = []
        line_bus_ids = []
        for i in range(self.n_line):
            problem_a_or = int(round(pyo.value(self.m.a_or[i]))) + 1
            problem_a_ex = int(round(pyo.value(self.m.a_ex[i]))) + 1

            if problem_a_or != obs.line_or_bus[i]:
                line_ids.append(i)
                line_sub_ids.append(obs.line_or_to_subid[i])
                line_bus_ids.append(problem_a_or)

            if problem_a_ex != obs.line_ex_bus[i]:
                line_ids.append(i)
                line_sub_ids.append(obs.line_ex_to_subid[i])
                line_bus_ids.append(problem_a_ex)

        action_dict = set_line_buses(
            line_ids=line_ids, sub_ids=line_sub_ids, bus_ids=line_bus_ids, action_dict=action_dict, obs=obs
        )

        return action_dict

    def fix_everything_outside_sub(self, sub_id: int) -> None:
        gen_ids = get_gen_ids_at_sub(sub_id, self.env)
        load_ids = get_load_ids_at_sub(sub_id, self.env)
        line_or_ids = get_line_or_ids_at_sub(sub_id, self.env)
        line_ex_ids = get_line_ex_ids_at_sub(sub_id, self.env)

        for gen_id in range(self.n_gen):
            if gen_id not in gen_ids:
                self.m.a_gen[gen_id].fix(self.obs.gen_bus[gen_id] - 1)

        for load_id in range(self.n_load):
            if load_id not in load_ids:
                self.m.a_load[load_id].fix(self.obs.load_bus[load_id] - 1)

        for line_or_id in range(self.n_line):
            if line_or_id not in line_or_ids:
                self.m.a_or[line_or_id].fix(self.obs.line_or_bus[line_or_id] - 1)

        for line_ex_id in range(self.n_line):
            if line_ex_id not in line_ex_ids:
                self.m.a_ex[line_ex_id].fix(self.obs.line_ex_bus[line_ex_id] - 1)

def main() -> None:
    warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)
    env_name = "l2rpn_case14_sandbox"
    # env_name = "l2rpn_icaps_2021_small"
    # env_name = "l2rpn_idf_2023"
    env = grid2op.make(env_name)
    obs = env.reset()
    print("here")
    problem = PyomoMINLP(env, obs, utilization_threshold=0.9)
    problem.add_bus_type_constraints()
    problem.add_power_flow_equations()
    problem.fix_everything_outside_sub(5)

    print("here")

    solver = pyo.SolverFactory('bonmin', executable='/home/todos/.idaes/bin/bonmin')
    result = solver.solve(problem.m, tee=True)

    action_dict = problem.get_action_dict(obs)
    action = env.action_space(action_dict)
    obs, reward, done, info = env.step(action)

    print(result.solver.termination_condition)

    # TODO ne valja
    #  treba prvo testirati power flow

if __name__ == "__main__":
    print("here")
    main()