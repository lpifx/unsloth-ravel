"""RAVEL-Blackboard + RMR-0.4 v0.6 native architecture & 4GB Train≈Infer Parity Engine."""

from .model import (
    RavelBlackboardConfig,
    RavelBlackboardForCausalLM,
    RmrSentinelBridge,
    KvmAdaptiveCompressor,
    chunked_cross_entropy,
)
from .parity_trainer import (
    TrainInferParityOptimizer,
    ParityTrainConfig,
    measure_vram_mb,
)
from .symbolic_verifier import SymbolicL0Verifier, verify_code_and_math
from .ledger_folio_kv import (
    HAS_LEDGER_TRITON,
    LedgerLastOccurrenceCache,
    FolioSsdKvArchive,
    build_ledger_index,
)
from .ema_slot_encoder import EmaSlotEncoder
from .reversible import ReversibleRavelBlock, InBackwardParityState, reversible_hf_dual_layer_apply
from .feature_steering import CollapseFreeFeatureSteerer, SteeringConfig
from .triton_kernels import (
    triton_reversible_fwd,
    triton_reversible_inv,
    triton_fused_lomo_sgd_step,
    triton_rmsnorm,
)
from .sublinear_hf_cache import (
    RavelSublinearDynamicCache,
    build_ledger_sublinear_causal_mask,
    folio_chunked_prefill,
    folio_prefilled_generate_scope,
    read_last_folio_kv_trace,
)
from .rmr_inference_bridge import (
    SharedRmrStore,
    RavelDualStreamInferenceController,
    get_shared_rmr_store,
    load_ravel_metadata,
    read_last_pytorch_rmr_trace,
)
from .paths import (
    get_workspace_root,
    get_llama_cpp_dir,
    get_llama_server_path,
    get_rmr_db_path,
)
from .universal_speculative import (
    UniversalOnlineEagleDrafter,
    SuffixNgramTrieDrafter,
    UniversalModelSpeculativeManager,
    UniversalHybridCandidateGenerator,
    universal_speculative_generate_scope,
    get_or_create_speculative_manager,
    release_speculative_manager,
    read_last_speculative_trace,
    find_compatible_gguf_draft,
)

__all__ = [
    "RavelBlackboardConfig",
    "RavelBlackboardForCausalLM",
    "RmrSentinelBridge",
    "KvmAdaptiveCompressor",
    "chunked_cross_entropy",
    "TrainInferParityOptimizer",
    "ParityTrainConfig",
    "measure_vram_mb",
    "SymbolicL0Verifier",
    "verify_code_and_math",
    "HAS_LEDGER_TRITON",
    "LedgerLastOccurrenceCache",
    "FolioSsdKvArchive",
    "build_ledger_index",
    "EmaSlotEncoder",
    "ReversibleRavelBlock",
    "InBackwardParityState",
    "CollapseFreeFeatureSteerer",
    "SteeringConfig",
    "triton_reversible_fwd",
    "triton_reversible_inv",
    "triton_fused_lomo_sgd_step",
    "triton_rmsnorm",
    "RavelSublinearDynamicCache",
    "build_ledger_sublinear_causal_mask",
    "folio_chunked_prefill",
    "folio_prefilled_generate_scope",
    "read_last_folio_kv_trace",
    "SharedRmrStore",
    "RavelDualStreamInferenceController",
    "get_shared_rmr_store",
    "load_ravel_metadata",
    "read_last_pytorch_rmr_trace",
    "UniversalOnlineEagleDrafter",
    "SuffixNgramTrieDrafter",
    "UniversalModelSpeculativeManager",
    "UniversalHybridCandidateGenerator",
    "universal_speculative_generate_scope",
    "get_or_create_speculative_manager",
    "release_speculative_manager",
    "read_last_speculative_trace",
    "find_compatible_gguf_draft",
]
