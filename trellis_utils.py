import imageio
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils
import utils3d
import torch
import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement
import torch.nn.functional as F

# def dilate_once(ss: torch.Tensor) -> torch.Tensor:
#     """
#     ss: [R,R,R] 0/1 占据 (bool 或 float)
#     返回: 膨胀一次后的 mask [R,R,R]
#     """
#     if ss.dtype != torch.float32:
#         ss = ss.float()
#     # [1,1,R,R,R]
#     vol = ss.unsqueeze(0).unsqueeze(0)
#     kernel = torch.ones((1,1,3,3,3), device=ss.device)
#     out = F.conv3d(vol, kernel, padding=1)  # 邻域求和
#     dilated = (out > 0).float()  # 只要邻域有点就置 1
#     return dilated[0]


def _make_kernel(connectivity: int, device):
    k = torch.zeros((1,1,3,3,3), device=device, dtype=torch.float32)
    # 不把中心放进核，避免“自带保留”，后面用 OR 保留原有体素
    offs = []
    if connectivity >= 6:
        offs += [(1,1,0),(1,1,2),(1,0,1),(1,2,1),(0,1,1),(2,1,1)]  # 6 面邻接
    if connectivity >= 18:
        # 加上边邻接（与中心相差两个轴中一个±1、另一个±1、第三个为0）
        for dx in (-1,1):
            for dy in (-1,1):
                offs += [(1+dx,1+dy,1),(1+dx,1,1+dy),(1,1+dx,1+dy)]
    if connectivity >= 26:
        # 加上角邻接（±1,±1,±1）
        for dx in (-1,1):
            for dy in (-1,1):
                for dz in (-1,1):
                    offs += [(1+dx,1+dy,1+dz)]
    for (i,j,k3) in offs:
        k[0,0,i,j,k3] = 1.0
    return k

@torch.no_grad()
def dilate_once(
    ss: torch.Tensor,                   # [R,R,R] 0/1
    connectivity: int = 6,              # 6/18/26
    neighbor_thresh: int = 1,           # 至少多少邻居为1才生长
    iterations: int = 1,                # 膨胀次数
    ring_only: bool = False,            # 仅新增外圈，不把原体素“放大成块”
):
    """
    返回: [R,R,R] float32 {0,1}
    """
    assert ss.ndim == 3
    dev = ss.device
    vol = (ss > 0).to(torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,R,R,R]
    K = _make_kernel(connectivity, dev)

    out = vol.clone()
    for _ in range(iterations):
        neigh = F.conv3d(out, K, padding=1)  # 统计邻居数（不含自己）
        grow = (neigh >= neighbor_thresh).to(out.dtype)
        if ring_only:
            # 只在原边界外生长：新增 = grow AND 非原有
            new = torch.clamp(out + torch.clamp(grow - out, min=0), 0, 1)
        else:
            # 新体素 = 原有 OR grow
            new = torch.clamp(out + grow, 0, 1)
        out = new
    return out[0]


def voxelize_unit_cube(xyz: torch.Tensor, resolution=64, open_upper_bound=True):
    """
    xyz: [N,3] 点云坐标（和你现在的一样，单位立方体中心在(0,0,0)）
    resolution: 体素分辨率
    open_upper_bound: True 时对上边界采用开区间 (<= 0.5 - eps)，避免 0.5 * resolution → 64 越界
    """
    device = xyz.device
    eps = 1e-6 if open_upper_bound else 0.0

    # 1) 仅保留在 [-0.5, 0.5]（或 [-0.5, 0.5-eps]）内的点
    valid = (xyz[:, 0] >= -0.5) & (xyz[:, 0] <= 0.5 - eps) & \
            (xyz[:, 1] >= -0.5) & (xyz[:, 1] <= 0.5 - eps) & \
            (xyz[:, 2] >= -0.5) & (xyz[:, 2] <= 0.5 - eps)
    kept_idx = valid.nonzero(as_tuple=False).squeeze(1)
    xyz_kept = xyz[kept_idx]  # [M,3]

    # 2) 映射到体素索引
    #    [-0.5,0.5) → [0,1) → [0,resolution)
    #    用 floor 可避免 0.5 映到 64，此外再 clamp 一次保险
    coords = torch.floor((xyz_kept + 0.5) * resolution).long()
    coords = torch.clamp(coords, 0, resolution - 1)

    # 3) 构建占据网格
    grid = torch.zeros(1, resolution, resolution, resolution, dtype=torch.long, device=device)
    grid[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1



    return grid, kept_idx, coords


def make_halfspace_mask(res=64, low=-0.5, high=0.5, device="cpu"):
    """
    构造一个 mask tensor, 形状 [1,1,res,res,res]
    - 空间范围 [low, high] (默认 -0.5 ~ 0.5)
    - x > 0 的体素标记为 0 (未知/待生成)
    - x <= 0 的体素标记为 1 (观测/保留)
    """
    delta = (high - low) / res
    # 所有体素中心的 x 坐标
    xs = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) * delta + low
    mask_x = (xs <= 0).to(torch.uint8)  # shape [res]
    # 扩展到 3D
    mask3d = mask_x[:, None, None].expand(res, res, res)  # [res,res,res]
    # 增加 batch/channel 维度
    mask = mask3d.unsqueeze(0).unsqueeze(0)  # [1,1,res,res,res]
    return mask

def voxel_to_pointcloud(voxel, save_path="repaint_results_bunny/partial_voxels.ply", normalize=True):
    """
    voxel: numpy array, shape (64, 64, 64) or (1, 64, 64, 64)
    save_path: 输出的 ply 文件路径
    normalize: 是否归一化到 [-0.5, 0.5]
    """
    # 去掉 batch/channel
    if voxel.ndim == 4:
        voxel = voxel[0]  # (64, 64, 64)

    

    # 获取占据点的索引 (z, y, x)
    x, y, z = np.nonzero(voxel > 0.5)

    # 拼成 (N, 3)
    points = np.stack([x, y, z], axis=-1).astype(np.float32)

    # 归一化到 [-0.5, 0.5] 区间
    if normalize:
        points = (points+0.5) / voxel.shape[0] - 0.5

    # 创建 ply 顶点数据
    vertex = np.array(
        [(p[1], p[2], p[0]) for p in points],
        dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    )

    # 保存为 PLY
    ply = PlyData([PlyElement.describe(vertex, 'vertex')], text=True)
    ply.write(save_path)
    # print(f"✅ 已保存 {len(points)} 个点到 {save_path}")


def farthest_point_sampling(points, k):
    N = points.shape[0]
    centroids = np.zeros((k,), dtype=np.int64)
    distances = np.ones((N,)) * 1e10

    farthest = np.random.randint(0, N)
    for i in range(k):
        centroids[i] = farthest
        centroid = points[farthest, :]
        dist = np.sum((points - centroid) ** 2, -1)
        distances = np.minimum(distances, dist)
        farthest = np.argmax(distances)
    return points[centroids]


import torch

def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Input:
        xyz: (B, N, 3) point cloud
        npoint: int, number of samples
    Return:
        centroids: (B, npoint) indices of sampled points
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)  # (B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)  # (B, N)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]
    return centroids

def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Input:
        points: (B, N, C)
        idx: (B, S)
    Return:
        new_points: (B, S, C)
    """
    B = points.shape[0]
    S = idx.shape[1]
    batch_indices = torch.arange(B, dtype=torch.long).view(B, 1).to(points.device)
    new_points = points[batch_indices, idx, :]
    return new_points



def voxelize(pcd: o3d.geometry.PointCloud, resolution: int = 64) -> torch.Tensor:
        """
        Voxelize a point cloud.

        Args:
            pcd (o3d.geometry.PointCloud): 点云
            resolution (int): 体素分辨率（默认 64）

        Returns:
            torch.Tensor: [N, 3] 的体素索引 (x, y, z)，int，CUDA
        """
        # 取点
        pts = np.asarray(pcd.points)  # [N,3]
        if pts.size == 0:
            return torch.empty((0, 3), dtype=torch.int64, device='cuda')

        # 归一化到 [-0.5, 0.5]^3（与 mesh 版本一致）
        aabb = np.stack([pts.min(0), pts.max(0)])
        center = (aabb[0] + aabb[1]) / 2.0
        scale = (aabb[1] - aabb[0]).max()
        scale = max(float(scale), 1e-12)           # 防退化
        pts = (pts - center) / scale
        eps = 1e-6
        pts = np.clip(pts, -0.5 + eps, 0.5 - eps)

        # 放回一个新的点云对象（避免改原对象）
        pcd_norm = o3d.geometry.PointCloud()
        pcd_norm.points = o3d.utility.Vector3dVector(pts)

        # 点云体素化（与 mesh 版对应的 within_bounds & voxel_size）
        vg = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
            pcd_norm,
            voxel_size=1.0 / resolution,
            min_bound=(-0.5, -0.5, -0.5),
            max_bound=( 0.5,  0.5,  0.5),
        )

        # 取稀疏体素索引 (x,y,z)
        idx = np.array([vox.grid_index for vox in vg.get_voxels()], dtype=np.int64)
        if idx.size == 0:
            return torch.empty((0, 3), dtype=torch.int64, device='cuda')

        # 去重（保险）
        idx = np.unique(idx, axis=0)

        return torch.from_numpy(idx).to(torch.int64).cuda()


def center_scale_from_gt_torch(gt: torch.Tensor, bound=0.5):
    """
    gt: [N, 3] torch.Tensor
    返回:
      center: [3] torch.Tensor
      scale :   () 标量张量（同 dtype/device）
    """
    assert gt.ndim == 2 and gt.size(1) == 3, "gt must be [N,3]"
    # AABB
    lo = gt.min(dim=0).values      # [3]
    hi = gt.max(dim=0).values      # [3]
    center = (lo + hi) / 2.0       # [3]
    # 最长边长度（标量张量），加极小值防退化
    scale = (hi - lo).max() /(2*bound)       # ()
    eps = torch.tensor(1e-12, dtype=gt.dtype, device=gt.device)
    scale = torch.clamp(scale, min=eps)
    return center, scale

def normalize_with_center_scale(pts: torch.Tensor, center: torch.Tensor, scale: torch.Tensor, eps=1e-6):
    """
    把点归一到 [-0.5, 0.5]^3（半开上界，避免越界）
    """
    pts_u = (pts - center) / scale
    # pts_u = pts_u.clamp(-0.5 + eps, 0.5 - eps)
    return pts_u


def denormalize_with_center_scale(pts: torch.Tensor, center: torch.Tensor, scale: torch.Tensor, eps=1e-6):
    """
    把点归一到 [-0.5, 0.5]^3（半开上界，避免越界）
    """
    pts_u = pts*scale + center
    # pts_u = pts_u.clamp(-0.5 + eps, 0.5 - eps)
    return pts_u

def __call__(self, data):
        ptcloud = data[self.ptcloud_key]
        bbox = data[self.bbox_key]

        # Calculate center, rotation and scale
        # References:
        # - https://github.com/wentaoyuan/pcn/blob/master/test_kitti.py#L40-L52
        center = (bbox.min(0) + bbox.max(0)) / 2
        bbox -= center
        yaw = np.arctan2(bbox[3, 1] - bbox[0, 1], bbox[3, 0] - bbox[0, 0])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        bbox = np.dot(bbox, rotation)
        scale = bbox[3, 0] - bbox[0, 0]
        bbox /= scale
        ptcloud = np.dot(ptcloud - center, rotation) / scale
        ptcloud = np.dot(ptcloud, [[1, 0, 0], [0, 0, 1], [0, 1, 0]])

        data[self.ptcloud_key] = ptcloud
        return data



def normalize_with_bbox(ptcloud, bbox_path):
    ptcloud = ptcloud.numpy()
    bbox = np.loadtxt(bbox_path, dtype=np.float32)

    # Calculate center, rotation and scale
    # References:
    # - https://github.com/wentaoyuan/pcn/blob/master/test_kitti.py#L40-L52
    center = (bbox.min(0) + bbox.max(0)) / 2
    bbox -= center
    yaw = np.arctan2(bbox[3, 1] - bbox[0, 1], bbox[3, 0] - bbox[0, 0])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    bbox = np.dot(bbox, rotation)
    scale = bbox[3, 0] - bbox[0, 0]
    bbox /= scale
    ptcloud = np.dot(ptcloud - center, rotation) / scale
    ptcloud = np.dot(ptcloud, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    ptcloud = torch.from_numpy(ptcloud)

    return ptcloud

# def normalize_with_bbox(ptcloud: torch.Tensor, bbox_path: str) -> torch.Tensor:
#     """
#     Normalize a point cloud using bounding box information.
#     ptcloud: [N, 3] torch.Tensor
#     bbox_path: str, path to bbox txt file (8x3)
#     return: normalized torch.Tensor of shape [N, 3]
#     """

#     # 1. 从文件读取 bbox（numpy -> torch）
#     bbox_np = np.loadtxt(bbox_path, dtype=np.float32)
#     bbox = torch.from_numpy(bbox_np).to(ptcloud.device)

#     # 2. 计算中心并平移
#     center = (bbox.min(0).values + bbox.max(0).values) / 2
#     bbox = bbox - center

#     # 3. 计算 yaw 旋转角
#     yaw = torch.atan2(bbox[3, 1] - bbox[0, 1], bbox[3, 0] - bbox[0, 0])
#     cos_yaw = torch.cos(yaw)
#     sin_yaw = torch.sin(yaw)
#     rotation = torch.tensor([
#         [cos_yaw, -sin_yaw, 0.0],
#         [sin_yaw,  cos_yaw, 0.0],
#         [0.0,      0.0,     1.0]
#     ], device=ptcloud.device, dtype=torch.float32)

#     # 4. 对 bbox 和 ptcloud 应用旋转 + 归一化
#     bbox = bbox @ rotation.T
#     scale = bbox[3, 0] - bbox[0, 0]
#     bbox = bbox / scale

#     ptcloud = (ptcloud - center) @ rotation.T / scale

#     # 5. 交换 y/z 轴
#     swap_mat = torch.tensor([
#         [1, 0, 0],
#         [0, 1, 0],
#         [0, 0, 1]
#     ], device=ptcloud.device, dtype=torch.float32)
#     ptcloud = ptcloud @ swap_mat.T

#     return ptcloud

def voxel_to_coords_xyz(voxel, order="XYZ"):
    """
    voxel: [1, X, Y, Z] 或 [X, Y, Z] 的 0/1 张量
    order: "XYZ" 表示 voxel 的维度就是 [X,Y,Z]
           "ZYX" 表示 voxel 的维度其实是 [Z,Y,X]（常见于 numpy 风格）
    return: coords (N,3) 的 LongTensor，(x,y,z) 体素索引
    """
    v = voxel
    if v.dim() == 4 and v.shape[0] == 1:
        v = v[0]                  # 去掉 batch 维
    assert v.dim() == 3, f"Expected 3D voxel, got {v.shape}"

    idx = torch.nonzero(v != 0, as_tuple=False)  # (N,3) 索引，顺序是 (dim0,dim1,dim2)
    if order.upper() == "XYZ":
        coords_xyz = idx                          # dim0=x, dim1=y, dim2=z
    elif order.upper() == "ZYX":
        coords_xyz = idx[:, [2, 1, 0]]            # (z,y,x) -> (x,y,z)
    elif order.upper() == "ZXY":
        coords_xyz = idx[:, [1, 2, 0]]  
    else:
        raise ValueError("order must be 'XYZ' or 'ZYX'")
    return coords_xyz.long()



def export_voxel_cubes_surface_from_indices(coords_xyz,
                                            voxel_size=1.0,
                                            origin=(0.0, 0.0, 0.0),
                                            rgb=(120, 120, 120),
                                            out_path="voxel_cubes_surface.ply"):
    """
    coords_xyz: (N,3) 体素索引 (x,y,z)，只包含占据=1 的位置
    voxel_size: 每个体素边长（世界坐标）
    origin    : 体素(0,0,0) 对应的世界坐标
    """
    # ---- 取 numpy & 整数化 & 去重 ----
    if hasattr(coords_xyz, "detach"):
        pts = coords_xyz.detach().cpu().numpy()
    else:
        pts = np.asarray(coords_xyz)
    pts = np.round(pts).astype(np.int64)
    pts = np.unique(pts, axis=0)
    if pts.size == 0:
        raise ValueError("no occupied voxels")

    # ---- 构建紧致稀疏占据网格（occ[z,y,x]）----
    mins = pts.min(axis=0)  # [xmin, ymin, zmin]
    maxs = pts.max(axis=0)
    X = int(maxs[0] - mins[0] + 1)
    Y = int(maxs[1] - mins[1] + 1)
    Z = int(maxs[2] - mins[2] + 1)

    occ = np.zeros((Z, Y, X), dtype=bool)  # 注意顺序 (z,y,x)
    xi = pts[:, 0] - mins[0]
    yi = pts[:, 1] - mins[1]
    zi = pts[:, 2] - mins[2]
    occ[zi, yi, xi] = True

    # ---- 正确的邻接检查（x=axis2, y=axis1, z=axis0）----
    # x 邻居（axis=2）
    x_minus = np.zeros_like(occ); x_minus[:, :, 1:]  = occ[:, :, :-1]
    x_plus  = np.zeros_like(occ); x_plus[:,  :, :-1] = occ[:, :,  1:]
    mask_xm = occ & (~x_minus)   # x- 面暴露
    mask_xp = occ & (~x_plus)    # x+ 面暴露

    # y 邻居（axis=1）
    y_minus = np.zeros_like(occ); y_minus[:, 1:, :]  = occ[:, :-1, :]
    y_plus  = np.zeros_like(occ); y_plus[:,  :-1, :] = occ[:,  1:, :]
    mask_ym = occ & (~y_minus)
    mask_yp = occ & (~y_plus)

    # z 邻居（axis=0）
    z_minus = np.zeros_like(occ); z_minus[1:, :, :]  = occ[:-1, :, :]
    z_plus  = np.zeros_like(occ); z_plus[ :-1, :, :] = occ[ 1:, :, :]
    mask_zm = occ & (~z_minus)
    mask_zp = occ & (~z_plus)

    # ---- 生成三角面（只导出暴露面）----
    vertices, faces, colors = [], [], []
    vmap = {}

    def v_id(p):
        key = (float(p[0]), float(p[1]), float(p[2]))
        idx = vmap.get(key)
        if idx is None:
            idx = len(vertices)
            vertices.append([key[0], key[1], key[2]])
            colors.append([int(rgb[0]), int(rgb[1]), int(rgb[2])])
            vmap[key] = idx
        return idx

    def add_quad(p0, p1, p2, p3):
        a, b, c, d = v_id(p0), v_id(p1), v_id(p2), v_id(p3)
        faces.append([a, b, c]); faces.append([a, c, d])

    # 体素索引 → 世界坐标边界
    def cube_bounds(k, j, i):  # k=z, j=y, i=x
        x0 = origin[0] + (mins[0] + i) * voxel_size
        x1 = origin[0] + (mins[0] + i + 1) * voxel_size
        y0 = origin[1] + (mins[1] + j) * voxel_size
        y1 = origin[1] + (mins[1] + j + 1) * voxel_size
        z0 = origin[2] + (mins[2] + k) * voxel_size
        z1 = origin[2] + (mins[2] + k + 1) * voxel_size
        return x0, x1, y0, y1, z0, z1

    # x- 面（x = x0）
    for k, j, i in np.argwhere(mask_xm):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1))
    # x+ 面（x = x1）
    for k, j, i in np.argwhere(mask_xp):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0))
    # y- 面（y = y0）
    for k, j, i in np.argwhere(mask_ym):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
    # y+ 面（y = y1）
    for k, j, i in np.argwhere(mask_yp):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0))
    # z- 面（z = z0）
    for k, j, i in np.argwhere(mask_zm):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0))
    # z+ 面（z = z1）
    for k, j, i in np.argwhere(mask_zp):
        x0, x1, y0, y1, z0, z1 = cube_bounds(k, j, i)
        add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))

    V = np.asarray(vertices, dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32)
    C = np.asarray(colors, dtype=np.uint8)

    # ---- 写 PLY（带顶点颜色）----
    with open(out_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(V)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(F)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(V, C):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
        for a, b, c in F:
            f.write(f"3 {a} {b} {c}\n")

    print(f"[OK] saved → {out_path}  (V={len(V)}, F={len(F)})")

    


    return out_path

