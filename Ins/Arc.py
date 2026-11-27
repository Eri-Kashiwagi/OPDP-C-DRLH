"""Travel distance, time and adjacency of a directed arc."""
class Arc(object):

    def __init__(self,
                 head_vertex, tail_vertex,
                 distance,
                 travel_time,
                 adj=1
                 ):

        self.head_vertex = head_vertex

        self.tail_vertex = tail_vertex

        self.arc = (self.head_vertex, self.tail_vertex)

        self.distance = distance

        self.travelTime = travel_time

        self.adj = adj

    def __repr__(self):

        return f'arc-{self.arc}={self.distance}|adj={self.adj}'
