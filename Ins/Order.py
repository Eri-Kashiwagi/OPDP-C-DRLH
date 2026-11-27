"""Paired pickup and delivery vertices of a request."""
class Order(object):

    def __init__(self,
                 order_id=0,
                 vertex_p=None,
                 vertex_d=None):

        self.orderID = order_id

        self.p = vertex_p
        self.d = vertex_d
