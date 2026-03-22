"""
华为昇腾 NPU 适配工具模块
提供 CUDA 到 NPU 的兼容性封装
"""

import os
import torch
import logging

logger = logging.getLogger(__name__)

# 检测昇腾环境
IS_ASCEND = False
try:
    import torch_npu
    IS_ASCEND = True
    logger.info("检测到华为昇腾 NPU 环境 (torch_npu)")
except ImportError:
    logger.info("使用标准 CUDA 环境")


def get_device_type():
    """获取设备类型"""
    return "npu" if IS_ASCEND else "cuda"


def device_count():
    """获取设备数量"""
    if IS_ASCEND:
        try:
            return torch.npu.device_count()
        except:
            return 0
    else:
        return torch.cuda.device_count()


def empty_cache():
    """清空缓存"""
    if IS_ASCEND:
        try:
            torch.npu.empty_cache()
        except:
            pass
    else:
        torch.cuda.empty_cache()


def synchronize(device=None):
    """同步设备"""
    if IS_ASCEND:
        try:
            if device is not None:
                torch.npu.synchronize(device)
            else:
                torch.npu.synchronize()
        except:
            pass
    else:
        if device is not None:
            torch.cuda.synchronize(device)
        else:
            torch.cuda.synchronize()


def get_device_string(device_id=0):
    """获取设备字符串"""
    if IS_ASCEND:
        return f"npu:{device_id}"
    else:
        return f"cuda:{device_id}"


def set_visible_devices(devices):
    """设置可见设备"""
    if IS_ASCEND:
        os.environ["ASCEND_VISIBLE_DEVICES"] = devices
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices


def get_visible_devices_env_name():
    """获取可见设备环境变量名"""
    return "ASCEND_VISIBLE_DEVICES" if IS_ASCEND else "CUDA_VISIBLE_DEVICES"


def init_process_group_backend():
    """获取分布式后端"""
    # 昇腾支持 hccl 后端，但也支持 nccl 兼容模式
    if IS_ASCEND:
        return "hccl"  # Huawei Collective Communication Library
    return "nccl"


def is_available():
    """检查设备是否可用"""
    if IS_ASCEND:
        try:
            return torch.npu.is_available()
        except:
            return False
    return torch.cuda.is_available()


class DeviceContext:
    """设备上下文管理器"""
    def __init__(self, device_id=0):
        self.device_id = device_id
        self.device_type = get_device_type()
        
    def __enter__(self):
        if IS_ASCEND:
            torch.npu.set_device(self.device_id)
        else:
            torch.cuda.set_device(self.device_id)
        return self
        
    def __exit__(self, *args):
        pass


def auto_device(tensor_or_module):
    """自动将张量或模块移动到可用设备"""
    if IS_ASCEND:
        return tensor_or_module.npu()
    else:
        return tensor_or_module.cuda()


def get_backend_name():
    """获取后端名称"""
    return "npu" if IS_ASCEND else "cuda"


def print_device_info():
    """打印设备信息"""
    if IS_ASCEND:
        print("=" * 60)
        print("华为昇腾 NPU 环境信息:")
        print("=" * 60)
        try:
            count = torch.npu.device_count()
            print(f"NPU 数量: {count}")
            for i in range(count):
                print(f"  NPU {i}: {torch.npu.get_device_name(i)}")
        except Exception as e:
            print(f"获取 NPU 信息失败: {e}")
        print("=" * 60)
    else:
        print("=" * 60)
        print("CUDA GPU 环境信息:")
        print("=" * 60)
        if torch.cuda.is_available():
            print(f"GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("CUDA 不可用")
        print("=" * 60)


# 兼容性补丁
def apply_ascend_patches():
    """应用昇腾兼容性补丁"""
    if IS_ASCEND:
        logger.info("应用昇腾兼容性补丁...")
        # 可以在这里添加其他必要的补丁
        pass
