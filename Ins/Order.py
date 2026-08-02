# -*- coding: utf-8 -*-
# @Time     : 2025-01-03-16:17


class Order(object):

    def __init__(self,
                 order_id=0,
                 vertex_p=None,
                 vertex_d=None):

        self.orderID = order_id

        self.p = vertex_p
        self.d = vertex_d