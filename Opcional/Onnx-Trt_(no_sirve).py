import tensorrt as trt
import os

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

onnx_models = {
    "estatico": r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_estatico.onnx",
    "dinamico": r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_dinamico.onnx"
}

trt_output_dir = r"C:\Users\GyroOH\Documents\RevistaIA\output"
os.makedirs(trt_output_dir, exist_ok=True)

def build_trt_engine(onnx_file_path, engine_file_path, input_shape, min_shape=None, opt_shape=None, max_shape=None):
    """
    input_shape: tuple de forma exacta si no es dinámico, ej: (1,3,224,224)
    min_shape, opt_shape, max_shape: tuples para perfil de optimización si input dinámico
    """
    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        config.set_flag(trt.BuilderFlag.FP16)

        print(f"📦 Parsing ONNX model: {onnx_file_path}")
        with open(onnx_file_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                raise RuntimeError("Error al parsear el ONNX")

        # Crear Optimization Profile si la red tiene inputs dinámicos
        profile = builder.create_optimization_profile()
        if min_shape is None:  # input fijo
            profile.set_shape("input", input_shape, input_shape, input_shape)
        else:  # input dinámico
            profile.set_shape("input", min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)

        print("⚙️ Building TensorRT engine...")
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("No se pudo construir el engine TRT")

        with open(engine_file_path, "wb") as f:
            f.write(serialized_engine)
        print(f"✅ Guardado engine TRT en: {engine_file_path}\n")


# === Estático (ResNet18, input 1x3x224x224) ===
build_trt_engine(
    onnx_models["estatico"],
    os.path.join(trt_output_dir, "modelo_estatico.trt"),
    input_shape=(1,3,224,224)
)

# === Dinámico (ResNet3D, input 1x3x16x112x112, secuencias dinámicas) ===
build_trt_engine(
    onnx_models["dinamico"],
    os.path.join(trt_output_dir, "modelo_dinamico.trt"),
    input_shape=(1,3,16,112,112),
    min_shape=(1,3,16,112,112),
    opt_shape=(1,3,16,112,112),
    max_shape=(4,3,16,112,112)  # permite batch hasta 4
)
