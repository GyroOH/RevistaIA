import os
import torch
import torchvision.models as models
from torchvision.models.video import r3d_18

# -------------------------
# RUTAS
# -------------------------
PTH_ESTATICO = r"C:\Users\GyroOH\Documents\RevistaIA\Nuevo_Modelo\EstaticoPrueba_18_6\Mejor_Modelo.pth"
PTH_DINAMICO = r"C:\Users\GyroOH\Documents\RevistaIA\Nuevo_Modelo\Dinamico2025298\Mejor_Modelo.pth"

OUTPUT_DIR = r"C:\Users\GyroOH\Documents\RevistaIA\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)  # crea la carpeta si no existe

ONNX_ESTATICO = os.path.join(OUTPUT_DIR, "modelo_estatico.onnx")
ONNX_DINAMICO = os.path.join(OUTPUT_DIR, "modelo_dinamico.onnx")

# -------------------------
# MODELO ESTÁTICO (ResNet18)
# -------------------------
print("Exportando modelo estático (ResNet18)...")
modelo_estatico = models.resnet18()
modelo_estatico.fc = torch.nn.Linear(modelo_estatico.fc.in_features, 6)
modelo_estatico.load_state_dict(torch.load(PTH_ESTATICO, map_location="cpu"))
modelo_estatico.eval()

dummy_input_static = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    modelo_estatico,
    dummy_input_static,
    ONNX_ESTATICO,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
    export_params=True  # incluye pesos en el mismo archivo
)
print(f"✅ Modelo estático exportado a ONNX: {ONNX_ESTATICO}")

# -------------------------
# MODELO DINÁMICO (ResNet3D)
# -------------------------
print("Exportando modelo dinámico (ResNet3D)...")
modelo_dinamico = r3d_18(weights=None)
modelo_dinamico.fc = torch.nn.Linear(modelo_dinamico.fc.in_features, 6)
modelo_dinamico.load_state_dict(torch.load(PTH_DINAMICO, map_location="cpu"))
modelo_dinamico.eval()

dummy_input_dynamic = torch.randn(1, 3, 16, 112, 112)

torch.onnx.export(
    modelo_dinamico,
    dummy_input_dynamic,
    ONNX_DINAMICO,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
    export_params=True
)
print(f"✅ Modelo dinámico exportado a ONNX: {ONNX_DINAMICO}")
