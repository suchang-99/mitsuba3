import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import smplx
import time
import torch
import torch.nn.functional as F
# 加上这一行
import torchvision.transforms.functional as TF
import drjit as dr
import mitsuba as mi
from mitsuba.scalar_rgb import Transform4f as T
from . import smpl
import torch
from tqdm import tqdm

mi.set_variant('cuda_ad_rgb')
torch.set_default_device('cuda:1')
import torch
import torch.nn.functional as F
import numpy as np
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    look_at_view_transform  # <-- 引入这个官方函数
)


class FastBodyRenderer:
    def __init__(self, resolution=128, device='cuda', smpl_model_path='models/smpl_models/'):
        self.resolution = resolution
        self.device = torch.device(device)

        # --- SMPL ---
        self.smpl_model = smplx.create(
            model_path=smpl_model_path,
            model_type='smpl',
            gender='male',
            batch_size=1,
        ).to(self.device)

        self.faces = self.smpl_model.faces_tensor.to(self.device)

        # --- Camera ---
        self.setup_camera()

        # --- Rasterizer ---
        self.raster_settings = RasterizationSettings(
            image_size=self.resolution,
            blur_radius=0.0,
            faces_per_pixel=1,
        )

        self.rasterizer = MeshRasterizer(
            cameras=self.cameras,
            raster_settings=self.raster_settings
        )

        self.mesh = None

    def setup_camera(self):
        R, T = look_at_view_transform(
            eye=((0.0, 1.0, 3.0),),
            at=((0.0, 1.0, 0.0),),
            up=((0.0, 1.0, 0.0),),
            device=self.device
        )

        f = (self.resolution / 2) / np.tan(np.deg2rad(60) / 2)
        f = torch.tensor(f, dtype=torch.float32, device=self.device)

        # Principal point at the exact center of the image to match Mitsuba
        cx = self.resolution / 2
        cy = self.resolution / 2
        principal_point = torch.tensor([[cx, cy]], device=self.device)

        self.cameras = PerspectiveCameras(
            focal_length=torch.tensor([[f, f]], device=self.device),
            principal_point=principal_point,
            R=R,
            T=T,
            image_size=torch.tensor([[self.resolution, self.resolution]], device=self.device),
            in_ndc=False,
            device=self.device,
        )

    def update_pose(self, pose, shape, translation):
        pose = torch.tensor(pose, device=self.device).view(1, -1).float()
        shape = torch.tensor(shape, device=self.device).view(1, -1).float()
        translation = torch.tensor(translation, device=self.device).view(1, -1).float()

        smpl_out = self.smpl_model(
            betas=shape,
            body_pose=pose[:, 3:],
            global_orient=pose[:, :3],
            transl=translation,
            return_verts=True
        )

        verts = smpl_out.vertices[0]
        self.mesh = Meshes(verts=[verts], faces=[self.faces])
        return verts

    def render_depth(self):
        fragments = self.rasterizer(self.mesh)
        z = fragments.zbuf[0, ..., 0]
        z[z < 0] = 0
        return self.zbuf_to_distance(z),z

    def zbuf_to_distance(self, z):
        H, W = z.shape
        y, x = torch.meshgrid(
            torch.arange(H, device=self.device),
            torch.arange(W, device=self.device),
            indexing='ij'
        )

        # Screen coordinates of pixel centers
        x_center = x + 0.5
        y_center = y + 0.5

        fx = self.cameras.focal_length[0, 0]
        fy = self.cameras.focal_length[0, 1]
        cx = self.cameras.principal_point[0, 0]
        cy = self.cameras.principal_point[0, 1]

        # Back-project to camera space (+X Left, +Y Up, +Z Forward)
        # In PyTorch3D: x_screen = cx - fx * X / Z => X = (cx - x_screen) * Z / fx
        X_cam = (cx - x_center) * z / fx
        Y_cam = (cy - y_center) * z / fy
        dist = torch.sqrt(X_cam ** 2 + Y_cam ** 2 + z ** 2)
        return dist

    def render_intensity(self):
        fragments = self.rasterizer(self.mesh)
        pix_to_face = fragments.pix_to_face[..., 0]
        bary = fragments.bary_coords[..., 0, :]

        meshes = self.mesh
        verts_list = meshes.verts_list()
        faces_list = meshes.faces_list()

        # --- 对齐 Mitsuba 的 Spot Light ---
        light_pos = torch.tensor([0.0, 0.0, 3.0], device=self.device)
        light_target = torch.tensor([0.0, 0.0, 0.0], device=self.device)
        light_dir = F.normalize(light_target - light_pos, dim=0)

        # Mitsuba spot light parameters
        cutoff_angle = 40.0
        beam_width = cutoff_angle * 0.75
        cutoff_angle_rad = np.deg2rad(cutoff_angle)
        beam_width_rad = np.deg2rad(beam_width)
        cos_cutoff = np.cos(cutoff_angle_rad)
        inv_transition_width = 1.0 / (cutoff_angle_rad - beam_width_rad)

        intensity_all = []

        for b in range(len(verts_list)):
            verts = verts_list[b]
            faces = faces_list[b]

            face_verts = verts[faces]
            v0, v1, v2 = face_verts[:, 0], face_verts[:, 1], face_verts[:, 2]
            normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
            normals = F.normalize(normals, dim=-1)

            pix = pix_to_face[b]
            bar = bary[b]

            H, W = pix.shape
            intensity = torch.zeros(H, W, device=self.device)
            valid = pix >= 0

            if valid.any():
                face_idx = pix[valid]
                tri = face_verts[face_idx]
                bcoords = bar[valid]

                pts = (tri * bcoords.unsqueeze(-1)).sum(dim=1)
                n = normals[face_idx]

                l = light_pos - pts
                dist2 = (l ** 2).sum(-1)
                l_norm = F.normalize(l, dim=-1)

                # Spot Light Falloff (Mitsuba linear falloff)
                cos_theta_spot = - (l_norm * light_dir).sum(-1)
                theta_spot = torch.acos(cos_theta_spot.clamp(min=-1.0+1e-7, max=1.0-1e-7))

                falloff = (cutoff_angle_rad - theta_spot) * inv_transition_width
                falloff = torch.clamp(falloff, min=0.0, max=1.0)
                falloff = torch.where(cos_theta_spot > cos_cutoff, falloff, torch.zeros_like(falloff))

                # Lambertian BRDF (single-sided)
                lambert = (n * l_norm).sum(-1).clamp(min=0)

                # Mitsuba intensity calculation
                val = (0.8 / np.pi) * 1000.0 * lambert * falloff / (dist2 + 1e-6)

                intensity[valid] = val

            intensity = intensity.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            # Mitsuba gaussian filter default is roughly sigma=0.5
            intensity = TF.gaussian_blur(intensity, kernel_size=5, sigma=0.5)
            intensity = intensity.squeeze(0).squeeze(0)  # (H, W)
            intensity_all.append(intensity)

        return torch.stack(intensity_all, dim=0)


    def depth_to_pointcloud(self, depth):
        H, W = depth.shape
        y, x = torch.meshgrid(
            torch.arange(H, device=self.device),
            torch.arange(W, device=self.device),
            indexing='ij'
        )

        fx = self.cameras.focal_length[0, 0]
        fy = self.cameras.focal_length[0, 1]
        cx = self.cameras.principal_point[0, 0]
        cy = self.cameras.principal_point[0, 1]

        # Pixel centers
        x_center = x + 0.5
        y_center = y + 0.5

        z = depth
        # 1. Camera space coordinates (+X Left, +Y Up, +Z Forward)
        X_cam = (cx - x_center) * z / fx
        Y_cam = (cy - y_center) * z / fy
        Z_cam = z

        p_cam = torch.stack([X_cam, Y_cam, Z_cam], dim=-1)

        # 2. World space transformation
        # PyTorch3D: v_cam = v_world @ R + T  =>  v_world = (v_cam - T) @ R.T
        R = self.cameras.R[0]  # world-to-view R
        T = self.cameras.T[0]  # world-to-view T

        p_world = (p_cam - T) @ R.T

        return p_world

    def trace(self, prev_depth=None):
        depth,z= self.render_depth()
        intensity = self.render_intensity()

        if prev_depth is None:
            velocity = torch.zeros_like(depth)
        else:
            velocity = depth - prev_depth

        PIR = torch.stack([depth, intensity.squeeze(), velocity], dim=-1)
        pc = self.depth_to_pointcloud(z)

        return PIR, pc, depth


class RayTracer:
    def __init__(self) -> None:
        self.PIR_resolution = 128
        self.scene = mi.load_dict(get_deafult_scene(res=self.PIR_resolution))
        self.params_scene = mi.traverse(self.scene)
        self.body = smpl.get_smpl_layer()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def gen_rays(self):
        sensor = self.scene.sensors()[0]
        film = sensor.film()
        sampler = sensor.sampler()
        film_size = film.crop_size()
        spp = 1
        total_sample_count = dr.prod(film_size) * spp
        if sampler.wavefront_size() != total_sample_count:
            sampler.seed(0, total_sample_count)

        pos = dr.arange(mi.UInt32, total_sample_count)
        pos //= spp
        scale = mi.Vector2f(1.0 / film_size[0], 1.0 / film_size[1])
        pos = mi.Vector2f(mi.Float(pos % int(film_size[0])),
                          mi.Float(pos // int(film_size[0])))
        rays, weights = sensor.sample_ray_differential(
            time=0,
            sample1=sampler.next_1d(),
            sample2=pos * scale,
            sample3=0
        )
        return rays

    def update_pose(self, pose_params, shape_params, translation=None):

        pose_params = torch.tensor(pose_params).view(1, -1)
        shape_params = torch.tensor(shape_params).view(1, -1)

        if translation is not None:
            transform = mi.Transform4f.translate(translation)
            transform = torch.tensor(transform.matrix).squeeze()

        vertices_mi = smpl.call_smpl_layer(pose_params, shape_params, self.body, need_face=False, transform=transform)

        self.params_scene['smpl.vertex_positions'] = dr.ravel(vertices_mi)
        self.params_scene.update()

    def update_sensor(self, origin, target):
        transform = mi.Transform4f.look_at(
            origin=origin,
            target=target,
            up=(0, 1, 0)
        )
        self.params_scene['sensor.to_world'] = transform
        self.params_scene['tx.to_world'] = transform
        self.params_scene.update()

    def trace(self):
        ray = self.gen_rays()
        si = self.scene.ray_intersect(ray)  # ray intersection
        intensity = mi.render(self.scene, spp=32)
        t = si.t

        # result=self.trace_3d(ray)
        #
        # assert result==t

        t[t > 9999] = 0
        distance = np.array(t).reshape(self.PIR_resolution, self.PIR_resolution)
        # print(distance.shape)
        # c=input()
        intensity = np.array(intensity)[:, :, 0]
        velocity = np.zeros((self.PIR_resolution, self.PIR_resolution))  # the velocity is zero for this static frame,
        # but will be calculated later by calculating the difference between two frames

        PIR = np.stack([distance, intensity, velocity], axis=2)
        pointclouds = np.array(
            si.p)  # We save the points here for faster calculation, it can be calculated from the PIR's distance + sensor's intrinsic metrix
        return PIR, pointclouds


def get_deafult_scene(res=512):
    integrator = mi.load_dict({
        'type': 'direct',
    })

    sensor = mi.load_dict({
        'type': 'perspective',
        'to_world': T.look_at(
            origin=(0, 1, 3),
            target=(0, 1, 0),
            up=(0, 1, 0)
        ),
        'fov': 60,
        'film': {
            'type': 'hdrfilm',
            'width': res,
            'height': res,
            'rfilter': {'type': 'gaussian'},
            'sample_border': True,
            'pixel_format': 'luminance',
            'component_format': 'float32',
        },
        'sampler': {
            'type': 'independent',
            'sample_count': 1,
            'seed': 42
        },
    })

    default_scene = {
        'type': 'scene',
        'integrator': integrator,
        'sensor': sensor,

        'while': {
            'type': 'diffuse',
            'reflectance': {'type': 'rgb', 'value': (0.8, 0.8, 0.8)},
        },
        'smpl': {
            'type': 'ply',
            'filename': 'models/male.ply',
            "mybsdf": {
                "type": "ref",
                "id": "while"
            },
        },

        'tx': {
            'type': 'spot',
            'cutoff_angle': 40,
            'to_world': T.look_at(
                origin=(0, 0, 3),
                target=(0, 0, 0),
                up=(0, 1, 0)
            ),
            'intensity': 1000.0,
        }

    }
    return default_scene


# =========================
# 对齐你原来的入口函数
# =========================
def trace_fast(motion_filename, resolution=128, smpl_model_path='models/'):
    smpl_data = np.load(motion_filename, allow_pickle=True)

    root_translation = smpl_data['root_translation']
    poses = smpl_data['pose']
    shapes = smpl_data['shape']

    renderer = FastBodyRenderer(resolution, smpl_model_path=smpl_model_path)

    PIRs = []
    pointclouds = []

    prev_depth = None
    body_offset = np.array([0, 1, 3])
    tmplist = []
    for i in tqdm(range(len(root_translation)), desc="Fast Rendering"):
        st = time.perf_counter()
        trans = root_translation[i] - body_offset

        renderer.update_pose(
            poses[i],
            shapes[0],
            trans
        )

        PIR, pc, depth = renderer.trace(prev_depth)

        PIRs.append(PIR)
        pointclouds.append(pc)

        prev_depth = depth.detach()
        tmplist.append(time.perf_counter() - st)
        break
    print(np.mean(tmplist))
    return PIRs, pointclouds


def trace(motion_filename):
    smpl_data = np.load(motion_filename, allow_pickle=True)
    root_translation = smpl_data['root_translation']
    max_distance = np.max(root_translation[:, 2]) + 2
    body_offset = np.array([0, 1, 3])
    sensor_origin = np.array([0, 0, 0])
    sensor_target = np.array([0, 0, -5])

    raytracer = RayTracer()
    PIRs = []
    pointclouds = []
    total_motion_frames = len(root_translation)

    tmplist = []
    for frame_idx in tqdm(range(0, total_motion_frames), desc="Rendering Body PIRs"):
        st = time.perf_counter()
        raytracer.update_pose(smpl_data['pose'][frame_idx], smpl_data['shape'][0],
                              np.array(root_translation[frame_idx]) - body_offset)
        PIR, pc = raytracer.trace()
        # print(PIR.shape,pc.shape)

        PIRs.append(torch.from_numpy(PIR).cuda())
        pointclouds.append(torch.from_numpy(pc).cuda())
        tmplist.append(time.perf_counter() - st)
        if (frame_idx > 8):
            break
        # break
    print(np.mean(tmplist))

    # pointclouds = torch.stack(pointclouds, dim=0)
    return PIRs, pointclouds
