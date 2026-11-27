"""Paired-request destruction operator."""
import random
from ALNS.OpsRemoval.DoRemoval import *


class RandomRemoval(object):

    def __repr__(self):
        return 'ALNS removal op: RandomRemoval'

    @ staticmethod
    def do_removal(sol,
                   ins,
                   removal_num):

        removal_orders = random.sample(ins.orderList, removal_num)

        removal_sol = order_removal(ins=ins,
                                    sol=sol,
                                    removal_orders=removal_orders)

        return removal_sol, removal_orders
