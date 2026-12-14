"""Write the USD files of the blocks and the box to packages/simulator/assets/objects/.

    python scripts/make_assets.py --headless

Only needed again after a size changes here or in color_matching/layout.py; the files are kept in the repository.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
AppLauncher.add_app_launcher_args(parser)
simulation_app = AppLauncher(parser.parse_args()).app

import math  # noqa: E402

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from color_matching import ASSETS_ROOT  # noqa: E402
from color_matching.layout import BOX_SIZE, BOX_WALL  # noqa: E402


def arc(radius, start, end, steps):
    return [(radius * math.cos(a), radius * math.sin(a)) for a in (start + (end - start) * i / steps for i in range(steps + 1))]


def new_object(name: str, kinematic: bool, mass: float | None = None) -> tuple[Usd.Stage, UsdShade.Material]:
    """A stage with one rigid body, /Object, and its single-color material."""
    stage = Usd.Stage.CreateNew(str(ASSETS_ROOT / "objects" / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(kinematic)
    if mass is not None:
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
    material = UsdShade.Material.Define(stage, "/Object/Material")
    shader = UsdShade.Shader.Define(stage, "/Object/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return stage, material


def prism(name: str, profile: list[tuple[float, float]], length: float, axis: str, caps: list[list[int]]) -> None:
    """A 0.1 kg block: ``profile`` (counter-clockwise, centred) extruded along ``axis`` ("x" or "y").

    ``caps`` are the polygons (indices into the profile) that fill each end. Collision uses the convex hull.
    """
    stage, material = new_object(name, kinematic=False, mass=0.1)
    n, half = len(profile), length / 2
    # (u, v) of the profile: u is the other horizontal axis, v is up.
    place = (lambda u, v, w: Gf.Vec3f(w, u, v)) if axis == "x" else (lambda u, v, w: Gf.Vec3f(-u, w, v))
    points = [place(u, v, w) for w in (half, -half) for u, v in profile]
    faces = [list(c) for c in caps] + [[n + i for i in reversed(c)] for c in caps]
    faces += [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    mesh = UsdGeom.Mesh.Define(stage, "/Object/Mesh")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.Save()


def make_bridge() -> None:
    """6.4 (x) x 4.8 (y) x 4.8 (z) cm block with a semicircular opening of 1.6 cm radius at the bottom."""
    x, z, steps = 0.032, 0.024, 16
    opening = [(u, v - z) for u, v in arc(0.016, math.pi, 0.0, steps)]
    profile = [(-x, -z), *opening, (x, -z), (x, z), (-x, z)]
    k = len(opening)  # opening points are 1..k; corners: 0, k + 1 (bottom right), k + 2 (top right), k + 3 (top left)
    middle = 1 + k // 2
    left = [[k + 3, i, i + 1] for i in range(0, middle)]
    right = [[k + 2, i, i + 1] for i in range(middle, k + 1)]
    prism("bridge_block", profile, 0.048, "y", left + right + [[k + 3, middle, k + 2]])


def make_cylinder() -> None:
    """3.6 cm diameter, 7.2 cm long, lying along x."""
    profile = arc(0.018, math.pi / 32, 2 * math.pi + math.pi / 32, 32)[:-1]  # a flat face at the bottom, so it does not roll
    prism("cylinder_block", profile, 0.072, "x", [list(range(32))])


def make_triangle() -> None:
    """5.0 cm base (x), 5.0 cm high (z), 3.5 cm thick (y)."""
    prism("triangle_block", [(-0.025, -0.025), (0.025, -0.025), (0.0, 0.025)], 0.035, "y", [[0, 1, 2]])


def make_box() -> None:
    """Open box from a floor and four walls; the origin is the centre of its underside. It does not move."""
    stage, material = new_object("box", kinematic=True)
    x, y, z = BOX_SIZE
    t = BOX_WALL
    parts = {
        "Floor": ((x, y, t), (0, 0, t / 2)),
        "WallFront": ((t, y, z - t), ((x - t) / 2, 0, (z + t) / 2)),
        "WallBack": ((t, y, z - t), (-(x - t) / 2, 0, (z + t) / 2)),
        "WallLeft": ((x - 2 * t, t, z - t), (0, (y - t) / 2, (z + t) / 2)),
        "WallRight": ((x - 2 * t, t, z - t), (0, -(y - t) / 2, (z + t) / 2)),
    }
    for name, (size, center) in parts.items():
        cube = UsdGeom.Cube.Define(stage, f"/Object/{name}")
        cube.CreateSizeAttr(1.0)
        cube.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    stage.Save()


(ASSETS_ROOT / "objects").mkdir(parents=True, exist_ok=True)
make_bridge()
make_cylinder()
make_triangle()
make_box()
print("Wrote", *sorted(p.name for p in (ASSETS_ROOT / "objects").iterdir()))
simulation_app.close()
