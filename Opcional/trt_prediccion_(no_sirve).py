import cv2, time, numpy as np, mediapipe as mp, json
from collections import deque
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# -------------------------
# CONFIG
# -------------------------
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
MODELO_ESTATICO_TRT = r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_estatico.trt"
MODELO_DINAMICO_TRT = r"C:\Users\GyroOH\Documents\RevistaIA\output\modelo_dinamico.trt"

JSON_ESTATICO = r"C:\Users\GyroOH\Documents\Proyecto_Inteligencia_Artificial\Modelos_estaticos\Prueba_18_6\CLASES_ID.json"
JSON_DINAMICO = r"C:\Users\GyroOH\Documents\Proyecto_Inteligencia_Artificial\Modelos_dinamicos\Prueba_14_6\CLASES_ID.json"

SEQ_LENGTH = 16
CONF_THRESH = 0.70
EMA_ALPHA = 0.6
MARGIN = 0.25

MEAN_STATIC = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3,1,1)
STD_STATIC  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3,1,1)

MEAN_3D = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(3,1,1,1)
STD_3D  = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(3,1,1,1)

# -------------------------
# SIMPLIFIED TRT INFERENCE
# -------------------------
def load_engine_and_context(trt_path):
    with open(trt_path, "rb") as f:
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    return engine, context

def simple_infer(engine, context, input_data):
    # For TensorRT 10.x, we need to use a different approach
    # Let's assume the first binding is input and the second is output
    try:
        # Try to get the binding names
        input_name = None
        output_name = None
        
        # Try to get the number of bindings
        num_bindings = engine.num_io_tensors
        for i in range(num_bindings):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_name = name
            else:
                output_name = name
                
        # Get shapes
        input_shape = context.get_tensor_shape(input_name)
        output_shape = context.get_tensor_shape(output_name)
    except:
        # Fallback if the above fails
        input_shape = (1, 3, 224, 224)  # Static model input shape
        output_shape = (1, len(clases_statico))  # Adjust based on number of classes
    
    # Allocate host memory for input and output
    input_host = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
    output_host = cuda.pagelocked_empty(trt.volume(output_shape), dtype=np.float32)
    
    # Allocate device memory
    input_device = cuda.mem_alloc(input_host.nbytes)
    output_device = cuda.mem_alloc(output_host.nbytes)
    
    # Copy input data
    np.copyto(input_host, input_data.ravel())
    cuda.memcpy_htod(input_device, input_host)
    
    try:
        # Set input tensor address
        context.set_tensor_address(input_name, input_device)
        context.set_tensor_address(output_name, output_device)
        
        # Execute inference
        context.execute_async_v3(0)
    except:
        # Fallback to simple execution if the above fails
        bindings = [int(input_device), int(output_device)]
        context.execute_v2(bindings=bindings)
    
    # Copy output back
    cuda.memcpy_dtoh(output_host, output_device)
    
    # Reshape output
    output = output_host.reshape(output_shape)
    
    # Free device memory immediately
    input_device.free()
    output_device.free()
    
    return output

# -------------------------
# MEDIA PIPE HANDS
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

def detectar_manos(frame, prev_bbox=None):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return prev_bbox

    x_all, y_all = [], []
    for hand in res.multi_hand_landmarks:
        x_all += [lm.x for lm in hand.landmark]
        y_all += [lm.y for lm in hand.landmark]

    x1, x2 = int(min(x_all)*w), int(max(x_all)*w)
    y1, y2 = int(min(y_all)*h), int(max(y_all)*h)
    dx, dy = x2-x1, y2-y1
    x1 = max(0, x1 - int(MARGIN*dx))
    x2 = min(w, x2 + int(MARGIN*dx))
    y1 = max(0, y1 - int(MARGIN*dy))
    y2 = min(h, y2 - int(MARGIN*dy))

    if prev_bbox:
        x1 = int(EMA_ALPHA*x1 + (1-EMA_ALPHA)*prev_bbox[0])
        y1 = int(EMA_ALPHA*y1 + (1-EMA_ALPHA)*prev_bbox[1])
        x2 = int(EMA_ALPHA*x2 + (1-EMA_ALPHA)*prev_bbox[2])
        y2 = int(EMA_ALPHA*y2 + (1-EMA_ALPHA)*prev_bbox[3])
    return (x1, y1, x2, y2)

# -------------------------
# CARGA DE JSON DE CLASES
# -------------------------
with open(JSON_ESTATICO,"r") as f:
    clases_statico = {v:k for k,v in json.load(f).items()}

with open(JSON_DINAMICO,"r") as f:
    clases_dinamico = {v:k for k,v in json.load(f).items()}

# -------------------------
# MAIN
# -------------------------
# Load engines and contexts
engine_static, context_static = load_engine_and_context(MODELO_ESTATICO_TRT)
engine_dynamic, context_dynamic = load_engine_and_context(MODELO_DINAMICO_TRT)

cap = cv2.VideoCapture(0)
frame_buffer = deque(maxlen=SEQ_LENGTH)
prev_bbox = None
modo = "Estatico"
pred_actual = "Iniciando..."
fps_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame,1)

        bbox = detectar_manos(frame, prev_bbox)
        if bbox:
            x1,y1,x2,y2 = bbox
            roi = frame[y1:y2, x1:x2]
            roi_dyn = cv2.resize(roi,(112,112))
            frame_buffer.append(roi_dyn.copy())

            move_score = np.linalg.norm(np.array(bbox)-np.array(prev_bbox)) if prev_bbox else 0
            if modo=="Estatico" and move_score>0.02: modo="Dinamico"
            elif modo=="Dinamico" and move_score<0.012: modo="Estatico"

            if modo=="Estatico":
                img = cv2.resize(roi,(224,224)).astype(np.float32)/255.0
                img = (img.transpose(2,0,1)-MEAN_STATIC)/STD_STATIC
                output = simple_infer(engine_static, context_static, img[np.newaxis])
                
                # Debug output shape
                print(f"Static model output shape: {output.shape}")
                
                # Handle different output shapes
                if output.ndim > 1:
                    # If output is 2D, take the first row
                    output = output[0]
                
                pred_idx = int(np.argmax(output))
                confidence = float(output[pred_idx])
                pred_actual = f"{clases_statico[pred_idx]} ({confidence:.2f})" if confidence>=CONF_THRESH else f"Confianza baja: {clases_statico[pred_idx]} ({confidence:.2f})"
            else:
                if len(frame_buffer)==SEQ_LENGTH:
                    clip = np.stack(list(frame_buffer), axis=1).astype(np.float32)/255.0
                    clip = (clip.transpose(3,1,0,2)-MEAN_3D)/STD_3D
                    output = simple_infer(engine_dynamic, context_dynamic, clip[np.newaxis])
                    
                    # Debug output shape
                    print(f"Dynamic model output shape: {output.shape}")
                    
                    # Handle different output shapes
                    if output.ndim > 1:
                        # If output is 2D, take the first row
                        output = output[0]
                    
                    pred_idx = int(np.argmax(output))
                    confidence = float(output[pred_idx])
                    pred_actual = f"{clases_dinamico[pred_idx]} ({confidence:.2f})" if confidence>=CONF_THRESH else f"Confianza baja: {clases_dinamico[pred_idx]} ({confidence:.2f})"
                else:
                    pred_actual = "Esperando secuencia completa..."

            prev_bbox = bbox
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        else:
            pred_actual = "No se detecta mano"

        fps = 1.0/(time.time()-fps_time)
        fps_time = time.time()
        cv2.putText(frame,f"FPS: {fps:.1f}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
        cv2.putText(frame,f"Modo: {modo}",(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
        cv2.putText(frame,f"Predicción: {pred_actual}",(10,90),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
        cv2.imshow("LSP TensorRT", frame)
        if cv2.waitKey(1) & 0xFF==27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    
    print("Program completed. Ignore any TensorRT cleanup errors.")