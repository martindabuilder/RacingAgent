import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,)

class TrackRunoff:
    def __init__(self, render, track, light_field=None):

        self.render = render
        self.track = track
        self.light_field = light_field
        self.root = None
        self.z = 0.02
        self.clearance = 15.4

        self.bands = [
            (0.0, 1.0, (0.88, 0.90, 0.92)),   # White edge
            (1.0, 2.0, (0.02, 0.30, 0.65)),   # Deep blue
            (2.0, 2.15, (0.82, 0.88, 0.92)),  # Thin white line
            (2.15, 3.2, (0.02, 0.48, 0.78)),  # Bright blue
            (3.2, 3.4, (0.85, 0.90, 0.93)),   # White separator
            (3.4, 4.5, (0.02, 0.30, 0.65)),   # Deep blue
            (4.5, 4.7, (0.85, 0.90, 0.93)),   # White separator
            (4.7, 5.8, (0.03, 0.43, 0.72)),   # Blue
            (5.8, 6.0, (0.85, 0.90, 0.93)),   # White separator
            (6.0, 7.2, (0.02, 0.30, 0.62)),   # Deep blue
            (7.2, 7.5, (0.82, 0.88, 0.92)),  # White line
            (7.5, self.clearance, (0.20, 0.22, 0.25)),  # Outer asphalt
        ]

    def _normals(self):
        centerline = np.asarray(self.track.centerline, dtype=float)[:, :2]
        count = len(centerline)
        tangents = np.zeros_like(centerline)

        for i in range(count):
            previous = centerline[(i - 1) % count]
            current = centerline[i]
            following = centerline[(i + 1) % count]
            incoming = current - previous
            outgoing = following - current
            incoming /= max(np.linalg.norm(incoming), 1e-9)
            outgoing /= max(np.linalg.norm(outgoing), 1e-9)

            tangent = incoming + outgoing

            length = np.linalg.norm(tangent)

            if length < 1e-8:
                tangent = outgoing
            else:
                tangent /= length

            tangents[i] = tangent

        normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        return normals

    def _offset_boundary(self, boundary, normals, sign, offset):
        result = np.zeros((len(boundary), 2), dtype=float)
        count = len(boundary)

        for i in range(count):
            previous = (i - 1) % count
            following = (i + 1) % count

            n1 = normals[previous] * sign
            n2 = normals[i] * sign

            denominator = 1.0 + np.dot(n1, n2)

            if denominator < 0.15:
                direction = normals[i] * sign
                result[i] = boundary[i, :2] + direction * offset
                continue

            miter = (n1 + n2) / denominator
            miter_length = np.linalg.norm(miter)

            # Prevent excessively long spikes in tight corners.
            max_miter = offset * 2.0

            if miter_length > max_miter:
                miter *= max_miter / miter_length

            result[i] = boundary[i, :2] + miter * offset

        return result


    def create(self):
        if self.root is not None:
            self.root.removeNode()

        left = np.asarray(self.track.left_boundary_3d, dtype=float)
        right = np.asarray(self.track.right_boundary_3d, dtype=float)

        normals = self._normals()
        count = len(left)

        vertices = []
        colors = []
        triangles = []

        for boundary, sign in ((left, 1.0), (right, -1.0)):
            for start, end, color in self.bands:
                base = len(vertices)
                for offset in (start, end):
                    xy = self._offset_boundary(boundary, normals, sign, offset)
                    z = boundary[:, 2] + self.z

                    for i in range(count):
                        vertices.append((xy[i, 0], xy[i, 1], z[i]))
                        colors.append(color)

                for i in range(count):
                    j = (i + 1) % count
                    a = base + i
                    b = base + j
                    c = base + count + i
                    d = base + count + j
                    triangles.append((a, b, c))
                    triangles.append((b, d, c))

        vertices = np.asarray(vertices, dtype=float)
        colors = np.asarray(colors, dtype=float)

        if self.light_field is not None:
            illumination = self.light_field.illumination(vertices, up=True)
            colors *= illumination

        colors = np.clip(colors, 0.0, 1.0)
        data = GeomVertexData("runoff", GeomVertexFormat.getV3c4(), Geom.UHStatic)
        data.setNumRows(len(vertices))

        vertex_writer = GeomVertexWriter(data, "vertex")
        color_writer = GeomVertexWriter(data, "color")

        for p, c in zip(vertices, colors):

            vertex_writer.addData3f(
                float(p[0]),
                float(p[1]),
                float(p[2])
            )

            color_writer.addData4f(
                float(c[0]),
                float(c[1]),
                float(c[2]),
                1.0
            )

        primitive = GeomTriangles(Geom.UHStatic)

        for triangle in triangles:
            primitive.addVertices(*triangle)

        primitive.closePrimitive()

        geom = Geom(data)
        geom.addPrimitive(primitive)

        node = GeomNode("yas_marina_runoff")
        node.addGeom(geom)

        self.root = self.render.attachNewNode(node)
        self.root.setTwoSided(True)
        self.root.setLightOff()

        print("Yas Marina blue runoff zones created.")

        return self.root