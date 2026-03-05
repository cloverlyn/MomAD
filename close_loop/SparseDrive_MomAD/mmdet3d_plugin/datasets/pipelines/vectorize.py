from typing import List, Tuple, Union, Dict

import numpy as np
from shapely.geometry import LineString
from numpy.typing import NDArray

from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet3d.core.bbox import Coord3DMode


@PIPELINES.register_module(force=True)
class VectorizeMap(object):
    """Generate vectoized map and put into `semantic_mask` key.
    Concretely, shapely geometry objects are converted into sample points (ndarray).
    We use args `sample_num`, `sample_dist`, `simplify` to specify sampling method.

    Args:
        roi_size (tuple or list): bev range .
        normalize (bool): whether to normalize points to range (0, 1).
        coords_dim (int): dimension of point coordinates.
        simplify (bool): whether to use simpily function. If true, `sample_num` \
            and `sample_dist` will be ignored.
        sample_num (int): number of points to interpolate from a polyline. Set to -1 to ignore.
        sample_dist (float): interpolate distance. Set to -1 to ignore.
    """

    def __init__(self, 
                 roi_size: Union[Tuple, List], 
                 normalize: bool,
                 coords_dim: int=2,
                 simplify: bool=False, 
                 sample_num: int=-1, 
                 sample_dist: float=-1, 
                 permute: bool=False
        ):
        self.coords_dim = coords_dim
        self.sample_num = sample_num
        self.sample_dist = sample_dist
        self.roi_size = np.array(roi_size)
        self.normalize = normalize
        self.simplify = simplify
        self.permute = permute

        if sample_dist > 0:
            assert sample_num < 0 and not simplify
            self.sample_fn = self.interp_fixed_dist
        elif sample_num > 0:
            assert sample_dist < 0 and not simplify
            self.sample_fn = self.interp_fixed_num
        else:
            assert simplify

    def interp_fixed_num(self, line: LineString) -> NDArray:
        ''' Interpolate a line to fixed number of points.
        
        Args:
            line (LineString): line
        
        Returns:
            points (array): interpolated points, shape (N, 2)
        '''

        distances = np.linspace(0, line.length, self.sample_num)
        sampled_points = np.array([list(line.interpolate(distance).coords) 
            for distance in distances]).squeeze()

        return sampled_points

    def interp_fixed_dist(self, line: LineString) -> NDArray:
        ''' Interpolate a line at fixed interval.
        
        Args:
            line (LineString): line
        
        Returns:
            points (array): interpolated points, shape (N, 2)
        '''

        distances = list(np.arange(self.sample_dist, line.length, self.sample_dist))
        # make sure to sample at least two points when sample_dist > line.length
        distances = [0,] + distances + [line.length,] 
        
        sampled_points = np.array([list(line.interpolate(distance).coords)
                                for distance in distances]).squeeze()
        
        return sampled_points
    
    def get_vectorized_lines(self, map_geoms: Dict) -> Dict:
        ''' Vectorize map elements. Iterate over the input dict and apply the 
        specified sample funcion.
        
        Args:
            line (LineString): line
        
        Returns:
            vectors (array): dict of vectorized map elements.
        '''

        vectors = {}
        for label, geom_list in map_geoms.items():
            vectors[label] = []
            for geom in geom_list:
                if geom.geom_type == 'LineString':
                    if self.simplify:
                        line = geom.simplify(0.2, preserve_topology=True)
                        line = np.array(line.coords)
                    else:
                        line = self.sample_fn(geom)
                    line = line[:, :self.coords_dim]

                    if self.normalize:
                        line = self.normalize_line(line)
                    if self.permute:
                        line = self.permute_line(line)
                    vectors[label].append(line)

                elif geom.geom_type == 'Polygon':
                    # polygon objects will not be vectorized
                    continue
                
                else:
                    raise ValueError('map geoms must be either LineString or Polygon!')
        return vectors
    
    def normalize_line(self, line: NDArray) -> NDArray:
        ''' Convert points to range (0, 1).
        
        Args:
            line (LineString): line
        
        Returns:
            normalized (array): normalized points.
        '''

        origin = -np.array([self.roi_size[0]/2, self.roi_size[1]/2])

        line[:, :2] = line[:, :2] - origin

        # transform from range [0, 1] to (0, 1)
        eps = 1e-5
        line[:, :2] = line[:, :2] / (self.roi_size + eps)

        return line
    
    def permute_line(self, line: np.ndarray, padding=1e5):
        '''
        (num_pts, 2) -> (num_permute, num_pts, 2)
        where num_permute = 2 * (num_pts - 1)
        '''
        is_closed = np.allclose(line[0], line[-1], atol=1e-3)
        num_points = len(line)
        permute_num = num_points - 1
        permute_lines_list = []
        if is_closed:
            pts_to_permute = line[:-1, :] # throw away replicate start end pts
            for shift_i in range(permute_num):
                permute_lines_list.append(np.roll(pts_to_permute, shift_i, axis=0))
            flip_pts_to_permute = np.flip(pts_to_permute, axis=0)
            for shift_i in range(permute_num):
                permute_lines_list.append(np.roll(flip_pts_to_permute, shift_i, axis=0))
        else:
            permute_lines_list.append(line)
            permute_lines_list.append(np.flip(line, axis=0))

        permute_lines_array = np.stack(permute_lines_list, axis=0)

        if is_closed:
            tmp = np.zeros((permute_num * 2, num_points, self.coords_dim))
            tmp[:, :-1, :] = permute_lines_array
            tmp[:, -1, :] = permute_lines_array[:, 0, :] # add replicate start end pts
            permute_lines_array = tmp

        else:
            # padding
            padding = np.full([permute_num * 2 - 2, num_points, self.coords_dim], padding)
            permute_lines_array = np.concatenate((permute_lines_array, padding), axis=0)
        
        return permute_lines_array
    
    def __call__(self, input_dict):
        if "map_geoms" not in input_dict:
            return input_dict
        map_geoms = input_dict['map_geoms']
        vectors = self.get_vectorized_lines(map_geoms)

        if self.permute:
            gt_map_labels, gt_map_pts = [], []
            for label, vecs in vectors.items():
                for vec in vecs:
                    gt_map_labels.append(label)
                    gt_map_pts.append(vec)
            input_dict['gt_map_labels'] = np.array(gt_map_labels, dtype=np.int64)
            input_dict['gt_map_pts'] = np.array(gt_map_pts, dtype=np.float32).reshape(-1, 2 * (self.sample_num - 1), self.sample_num, self.coords_dim)
        else:
            input_dict['vectors'] = DC(vectors, stack=False, cpu_only=True)
        
        return input_dict

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(simplify={self.simplify}, '
        repr_str += f'sample_num={self.sample_num}), '
        repr_str += f'sample_dist={self.sample_dist}), ' 
        repr_str += f'roi_size={self.roi_size})'
        repr_str += f'normalize={self.normalize})'
        repr_str += f'coords_dim={self.coords_dim})'

        return repr_str
    

@PIPELINES.register_module(force=True)
class RasterizeMap(object):
    def __init__(self, bev_h=200, bev_w=200, bev_extent=(-50, 50, -50, 50)):
        """
        地图栅格化器（适配nuScenes）
        Args:
            bev_h/bev_w: BEV分辨率
            bev_extent: BEV范围 (xmin, xmax, ymin, ymax) (m)
        """
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_extent = bev_extent
        self.num_channels = 4  # 可行驶区/车道线/路口/障碍物

    def world2bev(self, x, y):
        """世界坐标→BEV像素坐标"""
        xmin, xmax, ymin, ymax = self.bev_extent
        u = (x - xmin) / (xmax - xmin) * self.bev_w
        v = (y - ymin) / (ymax - ymin) * self.bev_h
        u = np.clip(u.astype(int), 0, self.bev_w - 1)
        v = np.clip(v.astype(int), 0, self.bev_h - 1)
        return u, v

    def rasterize_nuscenes(self, map_info):
        """
        栅格化nuScenes地图数据
        Args:
            map_info: dict，包含driveable_area/lane_lines/junctions
        Returns:
            bev_map: (200,200,4) 栅格化地图（np.uint8）
        """
        bev_map = np.zeros((self.bev_h, self.bev_w, self.num_channels), dtype=np.uint8)

        # 1. 可行驶区（通道0）
        for poly in map_info.get("driveable_area", []):
            if len(poly) < 3: continue
            poly_bev = [self.world2bev(p[0], p[1]) for p in poly]
            poly_bev = np.array(poly_bev, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(bev_map[..., 0], [poly_bev], 1)

        # 2. 车道线（通道1）
        for line in map_info.get("lane_lines", []):
            if len(line) < 2: continue
            line_bev = [self.world2bev(p[0], p[1]) for p in line]
            line_bev = np.array(line_bev, dtype=np.int32)
            for i in range(len(line_bev)-1):
                cv2.line(bev_map[..., 1], (line_bev[i][0], line_bev[i][1]),
                         (line_bev[i+1][0], line_bev[i+1][1]), 1, 2)

        # 3. 路口（通道2）
        for poly in map_info.get("junctions", []):
            if len(poly) < 3: continue
            poly_bev = [self.world2bev(p[0], p[1]) for p in poly]
            poly_bev = np.array(poly_bev, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(bev_map[..., 2], [poly_bev], 1)

        # 4. 障碍物（通道3，nuScenes开环无实时障碍物）
        bev_map[..., 3] = 0

        # 转换为torch张量：(H,W,C) → (1,C,H,W)
        bev_map_tensor = torch.from_numpy(bev_map).permute(2, 0, 1).unsqueeze(0).float()
        return bev_map_tensor
'''
class RasterizeMap(object):
    def __init__(self, bev_h=200, bev_w=200, bev_extent=(-50, 50, -50, 50)):
        """
        初始化地图栅格化器
        Args:
            bev_h/bev_w: BEV栅格图的高/宽（像素）
            bev_extent: BEV范围 (x_min, x_max, y_min, y_max)，单位m（自车为中心，前后50m/左右50m）
        """
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_extent = bev_extent
        # 语义通道定义（可扩展）：0-可行驶区，1-车道线，2-路口，3-障碍物
        self.num_channels = 4

    def world2bev(self, x, y):
        """
        世界坐标 → BEV栅格坐标（核心转换）
        Args:
            x/y: 世界坐标系下的坐标（自车为原点）
        Returns:
            u/v: 栅格图的像素坐标
        """
        x_min, x_max, y_min, y_max = self.bev_extent
        # 归一化到[0,1]
        u = (x - x_min) / (x_max - x_min) * self.bev_w
        v = (y - y_min) / (y_max - y_min) * self.bev_h
        # 转换为整数像素坐标，边界裁剪
        u = np.clip(u.astype(int), 0, self.bev_w - 1)
        v = np.clip(v.astype(int), 0, self.bev_h - 1)
        return u, v

    def rasterize(self, map_vectors):
        """
        核心栅格化函数（rasterizeMap）
        Args:
            map_vectors: 矢量地图数据，字典格式：
                {
                    "driveable_area": [np.array([[x1,y1], [x2,y2], ...]), ...],  # 可行驶区多边形
                    "lane_lines": [np.array([[x1,y1], [x2,y2], ...]), ...],      # 车道线点列
                    "junctions": [np.array([[x1,y1], [x2,y2], ...]), ...],       # 路口多边形
                    "obstacles": [np.array([x1,y1]), ...]                        # 障碍物坐标
                }
        Returns:
            bev_map: (bev_h, bev_w, num_channels) 栅格化地图，值为0/1（0=无，1=有）
        """
        # 初始化空栅格图
        bev_map = np.zeros((self.bev_h, self.bev_w, self.num_channels), dtype=np.uint8)

        # 1. 栅格化可行驶区域（通道0）
        for poly in map_vectors.get("driveable_area", []):
            if len(poly) < 3:
                continue
            # 转换多边形顶点到BEV像素坐标
            poly_bev = [self.world2bev(p[0], p[1]) for p in poly]
            poly_bev = np.array(poly_bev, dtype=np.int32).reshape((-1, 1, 2))
            # 填充多边形
            cv2.fillPoly(bev_map[..., 0], [poly_bev], 1)

        # 2. 栅格化车道线（通道1）
        for line in map_vectors.get("lane_lines", []):
            if len(line) < 2:
                continue
            line_bev = [self.world2bev(p[0], p[1]) for p in line]
            line_bev = np.array(line_bev, dtype=np.int32)
            # 绘制车道线（宽度2像素）
            for i in range(len(line_bev)-1):
                cv2.line(bev_map[..., 1], (line_bev[i][0], line_bev[i][1]),
                         (line_bev[i+1][0], line_bev[i+1][1]), 1, 2)

        # 3. 栅格化路口（通道2）
        for poly in map_vectors.get("junctions", []):
            if len(poly) < 3:
                continue
            poly_bev = [self.world2bev(p[0], p[1]) for p in poly]
            poly_bev = np.array(poly_bev, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(bev_map[..., 2], [poly_bev], 1)

        # 4. 栅格化障碍物（通道3）
        for (x, y) in map_vectors.get("obstacles", []):
            u, v = self.world2bev(x, y)
            # 绘制障碍物（3x3像素）
            cv2.circle(bev_map[..., 3], (u, v), 3, 1, -1)

        return bev_map

    def rasterize_nuscenes(self, nusc_map_info):
        """
        适配nuScenes数据集的栅格化（开环专用）
        Args:
            nusc_map_info: test.py加载的nuscenes帧数据中的map字段
        Returns:
            bev_map: 栅格化地图
        """
        # 转换nuScenes地图格式为通用map_vectors
        map_vectors = {
            "driveable_area": nusc_map_info["driveable_area"],
            "lane_lines": nusc_map_info["lane_lines"],
            "junctions": nusc_map_info["junctions"],
            "obstacles": []  # nuScenes开环无实时障碍物，可补充标注
        }
        return self.rasterize(map_vectors)

    def rasterize_carla(self, carla_map, ego_vehicle):
        """
        适配CARLA模拟器的栅格化（闭环专用）
        Args:
            carla_map: CARLA的map对象（from carla.Map）
            ego_vehicle: CARLA自车对象（获取自车位置作为原点）
        Returns:
            bev_map: 栅格化地图
        """
        # 获取自车位置（世界坐标）
        ego_transform = ego_vehicle.get_transform()
        ego_x, ego_y = ego_transform.location.x, ego_transform.location.y

        # 提取CARLA地图的车道拓扑
        topology = carla_map.get_topology()
        map_vectors = {
            "driveable_area": [],
            "lane_lines": [],
            "junctions": [],
            "obstacles": []
        }

        # 转换CARLA车道为矢量
        for lane in topology:
            waypoints = lane[0].lane.get_waypoints(distance=1.0)  # 每1m取一个点
            lane_coords = []
            for wp in waypoints:
                # 转换为以自车为中心的坐标
                x = wp.transform.location.x - ego_x
                y = wp.transform.location.y - ego_y
                lane_coords.append([x, y])
            map_vectors["lane_lines"].append(np.array(lane_coords))

            # 提取可行驶区域（车道左右边界）
            left_bound = lane[0].lane.get_left_boundary()
            right_bound = lane[0].lane.get_right_boundary()
            driveable_poly = []
            for lb, rb in zip(left_bound, right_bound):
                driveable_poly.append([lb.transform.location.x - ego_x, lb.transform.location.y - ego_y])
            for rb, lb in zip(reversed(right_bound), reversed(left_bound)):
                driveable_poly.append([rb.transform.location.x - ego_x, rb.transform.location.y - ego_y])
            map_vectors["driveable_area"].append(np.array(driveable_poly))

        return self.rasterize(map_vectors)
'''

@PIPELINES.register_module()
class LoadBEVMapMask(object):
    def __init__(self, bev_size=(200, 200)):
        self.bev_size = bev_size

    def __call__(self, results):
        map_path = results['map_path']
        bev_map = np.load(map_path)   # shape (H, W)
        bev_map = bev_map.astype(np.float32)
        results['bev_map'] = bev_map
        return results
