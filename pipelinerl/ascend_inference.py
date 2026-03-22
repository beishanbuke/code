"""
华为昇腾 NPU 兼容的推理模块
使用 Transformers 替代 vLLM 进行模型推理
"""

import asyncio
import logging
import os
import signal
import sys
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional

import torch
import torch.distributed as dist
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from pipelinerl.ascend_utils import IS_ASCEND, device_count, synchronize
from pipelinerl.finetune_loop import WeightUpdateRequest

logger = logging.getLogger(__name__)


class GenerateRequest(BaseModel):
    """生成请求"""
    messages: List[dict]
    max_tokens: int = 1024
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    stop: Optional[List[str]] = None


class GenerateResponse(BaseModel):
    """生成响应"""
    text: str
    usage: dict


class AscendInferenceServer:
    """
    昇腾 NPU 推理服务器
    使用 Transformers 原生接口替代 vLLM
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "npu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None
        self.process_group = None
        
    def load_model(self):
        """加载模型"""
        logger.info(f"正在加载模型: {self.model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left"
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            device_map="auto" if self.device == "auto" else None,
        )
        
        if self.device != "auto":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        logger.info("模型加载完成")
        
    def init_process_group(
        self,
        actor_idx: int,
        actor_ngpus: int,
        weight_update_group_init_method: str,
        weight_update_group_world_size: int,
    ):
        """初始化权重更新进程组"""
        import pipelinerl.torch_utils
        
        self.pg_rank = 1 + actor_idx * actor_ngpus
        logger.info(
            f"初始化权重更新进程组: rank={self.pg_rank}, "
            f"world_size={weight_update_group_world_size}"
        )
        
        backend = "hccl" if IS_ASCEND else "nccl"
        self.process_group = pipelinerl.torch_utils.init_extra_process_group(
            group_name="actor",
            backend=backend,
            init_method=weight_update_group_init_method,
            rank=self.pg_rank,
            world_size=weight_update_group_world_size,
        )
        
    def receive_weight_update(self, request: WeightUpdateRequest):
        """接收权重更新"""
        synchronize(self.device)
        
        for info in request.parameters_info:
            buffer = torch.empty(
                tuple(info.shape),
                dtype=self.dtype,
                device=self.device
            )
            dist.broadcast(buffer, src=0, group=self.process_group)
            
            # 加载权重到模型
            state_dict = {info.name: buffer}
            self.model.load_state_dict(state_dict, strict=False, assign=True)
            
        logger.info("权重更新完成")
        
    @torch.no_grad()
    async def generate(
        self,
        request: GenerateRequest
    ) -> GenerateResponse:
        """生成文本"""
        # 构建输入
        prompt_text = self.tokenizer.apply_chat_template(
            request.messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        input_length = inputs.input_ids.shape[1]
        
        # 生成配置
        generation_config = GenerationConfig(
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            do_sample=request.temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # 生成
        start_time = time.time()
        outputs = self.model.generate(
            **inputs,
            generation_config=generation_config,
        )
        generation_time = time.time() - start_time
        
        # 解码输出
        output_ids = outputs[0][input_length:]
        output_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        
        # 处理停止词
        if request.stop:
            for stop_str in request.stop:
                if stop_str in output_text:
                    output_text = output_text[:output_text.index(stop_str)]
        
        return GenerateResponse(
            text=output_text,
            usage={
                "prompt_tokens": input_length,
                "completion_tokens": len(output_ids),
                "total_tokens": input_length + len(output_ids),
                "generation_time": generation_time,
            }
        )


# 全局服务器实例
_server: Optional[AscendInferenceServer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动
    global _server
    model_path = os.environ.get("ASCEND_MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")
    
    device = "npu" if IS_ASCEND else "cuda"
    _server = AscendInferenceServer(
        model_path=model_path,
        device=device,
    )
    _server.load_model()
    
    yield
    
    # 关闭
    if _server and _server.process_group:
        dist.destroy_process_group(_server.process_group)


def create_app() -> FastAPI:
    """创建 FastAPI 应用"""
    app = FastAPI(title="POPE Ascend Inference Server", lifespan=lifespan)
    
    @app.post("/v1/chat/completions")
    async def chat_completions(request: dict):
        """OpenAI 兼容的聊天补全接口"""
        messages = request.get("messages", [])
        max_tokens = request.get("max_tokens", 1024)
        temperature = request.get("temperature", 0.8)
        top_p = request.get("top_p", 0.95)
        top_k = request.get("top_k", 50)
        stop = request.get("stop", None)
        
        gen_request = GenerateRequest(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop if isinstance(stop, list) else [stop] if stop else None,
        )
        
        response = await _server.generate(gen_request)
        
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": response.text,
                },
                "finish_reason": "stop",
            }],
            "usage": response.usage,
        }
    
    @app.get("/health")
    async def health():
        """健康检查"""
        return {"status": "healthy"}
    
    @app.post("/receive_weight_update")
    async def receive_weight_update(request: WeightUpdateRequest):
        """接收权重更新"""
        _server.receive_weight_update(request)
        return {"status": "ok"}
    
    return app


def run_server():
    """运行服务器"""
    import uvicorn
    
    host = os.environ.get("ASCEND_SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("ASCEND_SERVER_PORT", "8080"))
    
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
