"""saturncube: one fit/predict/evaluate interface across many model families."""
from .base import (BaseModel, REGISTRY, TIERS, TrainingCallback, TrainingDivergedError, TrainingReport, available, create,
                   register, tier_of, warmup)
from .vector import (MLP, DeepFeedforward, ResNet, DenseNet, Highway, SqueezeExcitation,
                     MixtureOfExperts, GatedMixtureOfExperts, Hypernetwork, ImplicitNetwork,
                     DeepEquilibrium, KAN, RBF, ExtremeLearningMachine, RandomNeuralNetwork)

from .rules import (FeedbackAlignment, DirectFeedbackAlignment, ForwardGradient, LocalErrorLearning,
                    SyntheticGradients, EquilibriumPropagation, ContrastiveHebbian, PredictiveCoding)
from .optim import OPTIMIZERS, Lion, LAMB, make_optimizer

from .unsupervised import (Autoencoder, DenoisingAutoencoder, VAE, MaskedPrediction, Contrastive,
                           BYOL, DeepClustering, HebbianLearner, TemporalContrastive, LatentPrediction,
                           EnergyBasedModel)
from .strategies import EWC, LwF, Replay, Distillation, distill, query
from .rl import (GridWorld, PotentialShaping, QLearning, SARSA, ExpectedSARSA, MonteCarloControl,
                 BernoulliBandit, EpsilonGreedyBandit, UCB1, ThompsonBandit, LinUCB, run_bandit,
                 OneHotObs, PointMass, SARSALambda, DynaQ, MaxEntIRL)
from .deeprl import (DQN, DoubleDQN, DuelingDQN, PrioritizedDQN, REINFORCE, ActorCritic, A2C, PPO, TRPO, SAC,
                     ModelBasedMPC, PreferenceRewardModel, LearnedRewardEnv, ReplayBuffer)

from .sequence import (SimpleRNN, ElmanNetwork, LSTM, GRU, BidirectionalRNN, BidirectionalLSTM,
                       BidirectionalGRU, ContinuousTimeRNN, NeuralStateSpace, S4, Mamba, PlasticRNN,
                       JordanNetwork, EchoStateNetwork, LiquidStateMachine, RTRLRNN, CNN1D, TCN)

from .attention import (MultiHeadAttention, LinearAttention, TransformerLayer, TransformerEncoder,
                        TransformerDecoder, LinearAttentionTransformer, LocalAttentionTransformer,
                        SparseAttentionTransformer, MultiQueryTransformer, GroupedQueryTransformer,
                        UniversalTransformer, MemoryAugmentedTransformer, Perceiver, SSMAttentionHybrid,
                        RecurrentAttention, RetrievalAugmented, EncoderDecoderTransformer, make_mask)

from .memory import (HopfieldNetwork, ModernHopfield, AssociativeMemory, ContentAddressableMemory,
                     ProductKeyMemory, ProductKeyMemoryNet, MemoryNetwork, KeyValueMemoryNetwork,
                     NeuralTuringMachine, DifferentiableNeuralComputer)

from .metric import (Siamese, TripletNetwork, TwinTower, ContrastiveEmbedding, PrototypicalNetwork,
                     RelationNetwork, MatchingNetwork)
from .meta import (Task, SineTasks, GaussianTasks, MAML, Reptile, transfer, fit_curriculum, fit_self_paced,
                   GenerativeReplay)

from .graph import (Graph, Tree, GraphConvolutionalNetwork, GraphAttentionNetwork, GraphSAGE,
                    GraphIsomorphismNetwork, MessagePassingNetwork, RelationalGCN, GraphTransformer,
                    GatedGraphNetwork, RecurrentGraphNetwork, HypergraphNeuralNetwork, ProgramGraphNetwork,
                    TreeLSTM, TreeStructuredNetwork, PointerNetwork, PointerGenerator)

from .pycode import check_python, run_py, PythonSandbox, python_facts, ExecutionError
from .search import GeneticAlgorithm, SuccessiveHalving, RandomSearch, SimulatedAnnealing
from .symbolic import (walk, tree_size, to_python, ParseError, StepLimitExceeded, EnumerativeSynthesizer, Datalog,
                       REACHABILITY_RULES)

from .retrieval import BM25Index, HashingEmbedder, VectorStore, CaseLibrary, tokenize_text
from .cognition import SM2Scheduler, InterleavedPractice, RevisionLoop, MetacognitiveMonitor
from .verify import (UnitTests, TestReport, check_property, differential_test, ints, lists, IntGen,
                     ListGen, PropertyResult)

from .codegen import GrammarGenerator, PY_GRAMMAR, TemplateFiller, TEMPLATES, BPETokenizer
from .experiment import (ArchitectureSpec, RandomArchitectureGenerator, MODULE_KINDS, validate, ablate_module,
                         ablate_edge, execute, latin_hypercube, full_factorial, bootstrap_ci, permutation_test,
                         holm_correction, config_hash, split_hash, manifest, Experiment, ExperimentResult)
from .classical import DecisionTree, RandomForest, KMeans, NaiveBayes

from .vision import CNN, CNNNet
from .detection import (DetectionRecord, DetectionDataset, discover_detection_dataset, find_images, read_yolo_labels,
                        read_voc_xml, read_coco_json, split_records, letterbox, letterbox_boxes, unletterbox_boxes,
                        box_iou, nms, evaluate_detections, collate_detection, collate_images)
from .spiking import SpikingNetwork, SelfOrganizingMap, LIFLayer

from .data import (load_dataset, Dataset, Prepared, Pipeline, TabularPreprocessor, Report, auto_model, AutoResult,
                   load_pipeline, check_arrays, split_indices)
from .evaluation import benchmark, BenchmarkResult, walk_forward_splits
from .text import TextVectorizer, TokenEncoder, TextModel
from .calibration import (log_loss, brier_score, expected_calibration_error, reliability_table, format_reliability,
                          PriorShift, TemperatureScaler, Calibrated)
from .ensemble import SeedEnsemble
from .lm import evaluate_lm, pack_tokens
from .architecture import Architecture, StackCore, available_blocks, describe_block, register_block
from .module_graph import ModuleGraph
from .trainer import EMA, Trainer

__version__ = "0.9.8"


def __getattr__(name):
    """Lazy shortcuts for the optional integrations: sc.hf, sc.mlflow, sc.vision_io, sc.detectors, sc.rust,
    sc.serving, sc.docker, sc.kubernetes and sc.MLflowCallback.
    Nothing third-party is imported until one of these is used, so `import saturncube` never needs them."""
    if name == "hf":
        from .integrations import huggingface
        return huggingface
    if name == "mlflow":
        from .integrations import mlflow
        return mlflow
    if name == "vision_io":
        from .integrations import opencv
        return opencv
    if name == "detectors":
        from .integrations import detectors
        return detectors
    if name in ("rust", "serving", "docker", "kubernetes"):
        import importlib
        return importlib.import_module(".integrations." + name, __name__)
    if name == "MLflowCallback":
        from .integrations.mlflow import MLflowCallback
        return MLflowCallback
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
