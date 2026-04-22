import vllm

class CFG:
    """
    Core Configuration that achieved the 40/50 AIMO3 Score.
    Variant B (Arya PRAMAN) Configuration.
    """
    # Model & Serving constraints
    model_path = "/kaggle/input/gpt-oss-120b/transformers/default/1"
    
    # CRITICAL TRICK 1: FP8 KV-Cache
    # Reduces VRAM footprint by 50%, allowing 64K context on an 80GB H100
    kv_cache_dtype = "fp8_e4m3"
    gpu_memory_utilization = 0.96
    
    # Inference Strategy (The Diversity Pivot)
    attempts = 8          # Reduced from 16 to allow deeper sampling
    temperature = 1.0     # Maximum entropy exploration to break Correlation Traps
    batch_size = 256
    early_stop = 4        # Consistency threshold (Consensus quorum K=4)

def initialize_llm():
    """Initializes the vLLM engine with FP8 support."""
    return vllm.LLM(
        model=CFG.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=CFG.gpu_memory_utilization,
        kv_cache_dtype=CFG.kv_cache_dtype,
        max_model_len=65536,
        enable_prefix_caching=True,
        trust_remote_code=True
    )

def generate_responses(llm, prompts):
    """
    CRITICAL TRICK 2: The Sampling Parameters
    Disabling top_p (setting to 1.0) and running at T=1.0 exposes the full
    vocabulary, ensuring independent reasoning agents do not fall into the same 
    correlated failure traps.
    """
    sampling_params = vllm.SamplingParams(
        n=CFG.attempts,
        temperature=CFG.temperature,
        top_p=1.0,            # Disable top-p filtering
        max_tokens=65536,     # Full context window support
        stop=["\n\n\n\n"],
        logprobs=1            # Required for Entropy-Weighted Consensus (1/H)
    )
    
    return llm.generate(prompts, sampling_params)
