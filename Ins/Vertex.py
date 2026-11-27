"""Location, demand and time window of a service or depot vertex."""
class Vertex(object):

    def __init__(self,
                 vertex_id=0,
                 p_or_d=None,
                 demand=0,
                 x_coord=0,
                 y_coord=0,
                 ready_time=0,
                 due_time=0):
        self.vertexID = vertex_id
        self.P_or_D = p_or_d
        self.demand = demand
        self.x_coord = x_coord
        self.y_coord = y_coord
        self.readyTime = ready_time
        self.dueTime = due_time

    def __repr__(self):
        return f'Ver[{self.vertexID}]: ({self.P_or_D},{self.demand},[{self.x_coord},{self.y_coord}],[{self.readyTime},{self.dueTime}])'
