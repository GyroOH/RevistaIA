import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

onnx_path = r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_dinamico.onnx"
with open(onnx_path, "rb") as f:
    parser.parse(f.read())

config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)

profile = builder.create_optimization_profile()
# Entrada: batch=1, canales=3, frames=16, alto=112, ancho=112
profile.set_shape("input", (1,3,16,112,112), (1,3,16,112,112), (1,3,16,112,112))
config.add_optimization_profile(profile)

engine = builder.build_serialized_network(network, config)
trt_path = r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_dinamico.trt"
with open(trt_path, "wb") as f:
    f.write(engine)

print("✅ Engine TRT dinámico generado con optimization profile")
