# # app.py
# import os
# import io
# import time
# import numpy as np
# import librosa
# import soundfile as sf
# from pydub import AudioSegment
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
# import torch
# import sys 

# # --- Configuration ---
# MODEL_NAME_SER = "superb/wav2vec2-base-superb-er"
# TARGET_SR_SER = 16000 

# # --- Global Model and Feature Extractor Loading (ONCE AT STARTUP) ---
# ser_feature_extractor = None
# ser_model_wav2vec2 = None
# device_ser = None # For PyTorch (CPU or GPU)
# ser_id2label = None # To store the model's ID to Label mapping

# print("--- Initializing SER Model ---")
# try:
#     print(f"⏳ Loading Wav2Vec2 SER feature extractor: {MODEL_NAME_SER}...")
#     ser_feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME_SER)
#     print(f"⏳ Loading Wav2Vec2 SER model: {MODEL_NAME_SER}...")
#     ser_model_wav2vec2 = AutoModelForAudioClassification.from_pretrained(MODEL_NAME_SER)

#     # Determine device
#     if torch.cuda.is_available():
#         device_ser = torch.device("cuda")
#         print("✅ CUDA (GPU) is available for SER. Using GPU.")
#     elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): # For Apple Silicon
#         device_ser = torch.device("mps")
#         print("✅ MPS (Apple Silicon GPU) is available for SER. Using MPS.")
#     else:
#         device_ser = torch.device("cpu")
#         print("✅ CUDA/MPS not available for SER. Using CPU.")
    
#     ser_model_wav2vec2.to(device_ser)
#     ser_model_wav2vec2.eval() # Set model to evaluation mode

#     # Get the model's label mapping
#     ser_id2label = ser_model_wav2vec2.config.id2label
#     print(f"✅ Wav2Vec2 SER model and feature extractor loaded successfully. Device: {device_ser}")
#     print(f"   Model expects {TARGET_SR_SER} Hz. Output labels: {ser_id2label}")

# except Exception as e:
#     print(f"🔴 FATAL ERROR loading Wav2Vec2 SER model/feature extractor: {e}", file=sys.stderr)
#     print("   Please ensure you have a working internet connection for the first download.", file=sys.stderr)
#     # Exit if core models can't load, or handle gracefully
#     # For now, we'll let it run, but endpoints will fail if models are None

# # --- Custom Emotion Response Mapping ---
# # Adjust keys to be lowercase and match the labels from ser_id2label
# EMOTION_RESPONSES = {
#     "neutral": "You seem to be doing great. Keep going!",
#     "happy": "Keep it up! You sound happy and positive!",
#     "angry": "You sound a bit angry. Perhaps taking a moment or talking to our chatbot could help?",
#     "sad": "You seem down. The chatbot is here if you need someone to talk to, or remember to reach out to someone you trust.",
#     "error_processing": "Sorry, I had trouble processing the audio for emotion detection.",
#     "unknown_emotion": "I detected an emotion, but it's one I'm still learning to clearly define. How are you feeling?"
# }

# # --- Flask App Initialization ---
# app = Flask(__name__)
# CORS(app) # Enable Cross-Origin Resource Sharing for frontend requests

# # --- Helper for Timing (Optional) ---
# def calc_time(func):
#     def inner(*args, **kwargs):
#         st = time.time()
#         result = func(*args, **kwargs)
#         end = time.time() - st
#         print(f"⏱️  Total time for {func.__name__}: {(end * 1000):.2f} ms")
#         return result
#     return inner

# # --- Core SER Prediction Function ---
# @calc_time
# def get_emotion_prediction(audio_samples_raw, original_sr):
#     global ser_feature_extractor, ser_model_wav2vec2, device_ser, ser_id2label

#     if not all([ser_feature_extractor, ser_model_wav2vec2, device_ser, ser_id2label]):
#         print("🔴 SER model components not loaded.", file=sys.stderr)
#         return "error_processing"

#     try:
#         # 1. Ensure audio is float32 numpy array
#         # (pydub/soundfile should handle this if read with dtype='float32')
#         processed_audio = np.array(audio_samples_raw).astype(np.float32)

#         # 2. Resample to the target sampling rate of the Wav2Vec2 model (16kHz)
#         if original_sr != TARGET_SR_SER:
#             print(f"Resampling audio from {original_sr} Hz to {TARGET_SR_SER} Hz.")
#             processed_audio = librosa.resample(y=processed_audio, orig_sr=original_sr, target_sr=TARGET_SR_SER)
        
#         # 3. Preprocess audio using the model's feature extractor
#         inputs = ser_feature_extractor(
#             processed_audio,
#             sampling_rate=TARGET_SR_SER,
#             return_tensors="pt", # Return PyTorch tensors
#             padding=True         # Pad or truncate to model's expected input size
#         )

#         # Move input tensors to the selected device
#         input_values = inputs.input_values.to(device_ser)
#         attention_mask = inputs.attention_mask.to(device_ser) if hasattr(inputs, 'attention_mask') else None

#         # 4. Make prediction
#         with torch.no_grad(): # Disable gradient calculations for inference
#             if attention_mask is not None:
#                 logits = ser_model_wav2vec2(input_values, attention_mask=attention_mask).logits
#             else:
#                 logits = ser_model_wav2vec2(input_values).logits
        
#         # 5. Get predicted class ID and map to label
#         predicted_id = torch.argmax(logits, dim=-1).item()
#         predicted_label = ser_id2label.get(predicted_id, "unknown_emotion_id") # Get label or a default
        
#         print(f"Predicted Emotion ID: {predicted_id}, Label: {predicted_label}")
#         return predicted_label.lower() # Return lowercase label

#     except Exception as e:
#         print(f"🔴 Error during emotion prediction: {e}", file=sys.stderr)
#         import traceback
#         traceback.print_exc(file=sys.stderr)
#         return "error_processing"


# # --- Unified Flask Endpoint for SER (Handles Recorded and Uploaded Audio) ---
# @app.route('/predict-emotion-from-file', methods=['POST'])
# def predict_ser_route():
#     if 'audio' not in request.files: # Expecting file under 'audio' key from frontend
#         return jsonify({'error': 'No audio file provided in "audio" field'}), 400
    
#     file = request.files['audio']
#     if file.filename == '':
#         return jsonify({'error': 'No selected file'}), 400

#     try:
#         with io.BytesIO(file.read()) as audio_blob:
#             # Attempt to load with Pydub (requires FFmpeg for many formats)
#             try:
#                 audio_segment_pydub = AudioSegment.from_file(audio_blob, format=file.content_type.split('/')[-1] if file.content_type else None)
#                 original_sr = audio_segment_pydub.frame_rate
#                 # Convert to mono float32 numpy array
#                 samples_raw = np.array(audio_segment_pydub.set_channels(1).get_array_of_samples()).astype(np.float32)
#                 if audio_segment_pydub.sample_width == 2: # 16-bit int
#                     samples_raw /= np.iinfo(np.int16).max
#             except Exception as pydub_error:
#                 print(f"⚠️ Pydub failed to load audio ({pydub_error}). Trying soundfile.", file=sys.stderr)
#                 audio_blob.seek(0) # Reset stream position for the next library
#                 try:
#                     samples_raw, original_sr = sf.read(audio_blob, dtype='float32')
#                     if samples_raw.ndim > 1 and samples_raw.shape[1] > 1: # If stereo
#                          samples_raw = np.mean(samples_raw, axis=1) # Basic mono conversion
#                 except Exception as sf_error:
#                     print(f"🔴 Soundfile also failed to load audio: {sf_error}", file=sys.stderr)
#                     return jsonify({'error': f'Could not process audio format. Pydub: {pydub_error}, Soundfile: {sf_error}'}), 415

#         # Get emotion prediction using the Wav2Vec2 model
#         emotion_label = get_emotion_prediction(samples_raw, original_sr)
        
#         # Get custom message
#         message = EMOTION_RESPONSES.get(emotion_label, EMOTION_RESPONSES["unknown_emotion"])
        
#         return jsonify({
#             'filename': file.filename, 
#             'predicted_emotion': emotion_label, 
#             'message': message
#         })

#     except Exception as e:
#         print(f"❌ Unhandled error in /predict-ser route: {str(e)}", file=sys.stderr)
#         import traceback
#         traceback.print_exc(file=sys.stderr)
#         return jsonify({'error': f'An unexpected server error occurred: {str(e)}'}), 500


# # --- Placeholder for your RAG Chatbot (if you want to keep it in the same app) ---
# # You would have your RAG loading and route definitions here.
# # For now, just a simple index route.
# @app.route("/")
# def index():
#     return jsonify({"message": "Speech Emotion Recognition API with Wav2Vec2 is running!"})


# if __name__ == "__main__":
#     if ser_model_wav2vec2 and ser_feature_extractor:
#         print("🚀 Starting Flask development server for SER...")
#         # Use a unique port if you run multiple Flask apps
#         app.run(host='0.0.0.0', port=5001, debug=True) 
#     else:
#         print("🔴 Critical SER components failed to load. Flask app will not start properly.", file=sys.stderr)








# app_ehcalabres_ser.py

import os
import io
import time
import numpy as np
import librosa
import soundfile as sf
from pydub import AudioSegment # For format conversion from blob
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import sys

# --- Configuration ---
MODEL_NAME_SER = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
TARGET_SR_SER = 16000  # Wav2Vec2 models like this typically expect 16kHz

# --- Global Model and Feature Extractor Loading (ONCE AT STARTUP) ---
ser_feature_extractor = None
ser_model_ehcalabres = None # Renamed model variable for clarity
device_ser = None
ser_id2label = None # To store the model's ID to Label mapping

print("--- Initializing SER Model (ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition) ---")
try:
    print(f"⏳ Loading feature extractor: {MODEL_NAME_SER}...")
    ser_feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME_SER)
    print(f"⏳ Loading model: {MODEL_NAME_SER}...")
    ser_model_ehcalabres = AutoModelForAudioClassification.from_pretrained(MODEL_NAME_SER)

    # Determine device
    if torch.cuda.is_available():
        device_ser = torch.device("cuda")
        print("✅ CUDA (GPU) is available for SER. Using GPU.")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device_ser = torch.device("mps")
        print("✅ MPS (Apple Silicon GPU) is available for SER. Using MPS.")
    else:
        device_ser = torch.device("cpu")
        print("✅ CUDA/MPS not available for SER. Using CPU.")
    
    ser_model_ehcalabres.to(device_ser)
    ser_model_ehcalabres.eval() # Set model to evaluation mode

    # Get the model's label mapping
    ser_id2label = ser_model_ehcalabres.config.id2label
    print(f"✅ SER model and feature extractor loaded successfully. Device: {device_ser}")
    print(f"   Model expects {TARGET_SR_SER} Hz. Output labels (ID: Label): {ser_id2label}")

except Exception as e:
    print(f"🔴 FATAL ERROR loading SER model/feature extractor ({MODEL_NAME_SER}): {e}", file=sys.stderr)
    print("   Please ensure you have a working internet connection for the first download.", file=sys.stderr)
    # Consider exiting or setting flags so endpoints report service unavailability

# --- Custom Emotion Response Mapping (ADJUST BASED ON ACTUAL ser_id2label) ---
# Example based on common 8-class SER:
EMOTION_RESPONSES = {
    "neutral": "You seem to be in a neutral state. Is there anything specific on your mind?",
    "happy": "It sounds like you're happy! That's great to hear.",
    "sad": "I sense some sadness. Remember it's okay to feel this way, and support is available.",
    "angry": "It seems you might be feeling angry. Sometimes expressing it can help, or perhaps our chatbot can offer some calming strategies.",
    "fearful": "I'm detecting a hint of fear. If you're feeling anxious, take a moment to breathe.", # 'fearful' is common for this model
    "disgust": "It sounds like you might be feeling disgust. If something is bothering you, feel free to share.",
    "surprised": "Oh, you sound surprised! I hope it's a pleasant one.",
    "calm": "You sound calm and composed. That's a good state to be in.", # Some models might include 'calm'
    "error_processing": "Sorry, I had trouble processing the audio for emotion detection.",
    "unknown_emotion": "I'm still learning to define this emotion clearly. How would you describe how you're feeling?"
}

# --- Flask App Initialization ---
app = Flask(__name__)
CORS(app)

# --- Helper for Timing (Optional) ---
def calc_time(func):
    def inner(*args, **kwargs):
        st = time.time()
        result = func(*args, **kwargs)
        end = time.time() - st
        print(f"⏱️  Total time for {func.__name__}: {(end * 1000):.2f} ms")
        return result
    return inner

# --- Core SER Prediction Function ---
@calc_time
def get_emotion_prediction(audio_samples_raw, original_sr):
    global ser_feature_extractor, ser_model_ehcalabres, device_ser, ser_id2label # Use correct model variable

    if not all([ser_feature_extractor, ser_model_ehcalabres, device_ser, ser_id2label]):
        print("🔴 SER model components not loaded.", file=sys.stderr)
        return "error_processing"

    try:
        processed_audio = np.array(audio_samples_raw).astype(np.float32)

        if original_sr != TARGET_SR_SER:
            print(f"Resampling audio from {original_sr} Hz to {TARGET_SR_SER} Hz.")
            processed_audio = librosa.resample(y=processed_audio, orig_sr=original_sr, target_sr=TARGET_SR_SER)
        
        inputs = ser_feature_extractor(
            processed_audio,
            sampling_rate=TARGET_SR_SER,
            return_tensors="pt",
            padding=True
        )

        input_values = inputs.input_values.to(device_ser)
        attention_mask = inputs.attention_mask.to(device_ser) if hasattr(inputs, 'attention_mask') else None

        with torch.no_grad():
            if attention_mask is not None:
                logits = ser_model_ehcalabres(input_values, attention_mask=attention_mask).logits
            else:
                logits = ser_model_ehcalabres(input_values).logits
        
        predicted_id = torch.argmax(logits, dim=-1).item()
        # Use the globally stored ser_id2label from the loaded model's config
        predicted_label = ser_id2label.get(predicted_id, "unknown_emotion") # Default if ID not in map
        
        print(f"Predicted Emotion ID: {predicted_id}, Label: {predicted_label}, Logits: {logits.squeeze().cpu().numpy()}")
        return predicted_label.lower()

    except Exception as e:
        print(f"🔴 Error during emotion prediction: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return "error_processing"


# --- Unified Flask Endpoint for SER ---
@app.route('/predict-emotion', methods=['POST']) # Changed endpoint to be more generic
def predict_emotion_route():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided in "audio" field'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        with io.BytesIO(file.read()) as audio_blob:
            audio_format_hint = None
            if file.filename and '.' in file.filename:
                file_extension = file.filename.rsplit('.', 1)[1].lower()
                if file_extension in ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm']:
                    audio_format_hint = file_extension
            
            # Attempt to load with Pydub
            try:
                if audio_format_hint:
                    audio_segment_pydub = AudioSegment.from_file(audio_blob, format=audio_format_hint)
                else: # Let pydub try to infer if no hint or unknown extension
                    audio_segment_pydub = AudioSegment.from_file(audio_blob)
                
                original_sr = audio_segment_pydub.frame_rate
                samples_raw = np.array(audio_segment_pydub.set_channels(1).get_array_of_samples()).astype(np.float32)
                if audio_segment_pydub.sample_width == 2: # 16-bit int
                    samples_raw /= np.iinfo(np.int16).max
            except Exception as pydub_error:
                print(f"⚠️ Pydub failed to load audio ({pydub_error}). Trying soundfile.", file=sys.stderr)
                audio_blob.seek(0)
                try:
                    samples_raw, original_sr = sf.read(audio_blob, dtype='float32')
                    if samples_raw.ndim > 1 and samples_raw.shape[1] > 1:
                         samples_raw = np.mean(samples_raw, axis=1)
                except Exception as sf_error:
                    print(f"🔴 Soundfile also failed to load audio: {sf_error}", file=sys.stderr)
                    return jsonify({'error': f'Could not process audio format. Pydub: {pydub_error}, Soundfile: {sf_error}'}), 415
        
        emotion_label = get_emotion_prediction(samples_raw, original_sr)
        message = EMOTION_RESPONSES.get(emotion_label, EMOTION_RESPONSES["unknown_emotion"])
        
        return jsonify({
            'filename': file.filename,
            'predicted_emotion': emotion_label,
            'message': message
        })

    except Exception as e:
        print(f"❌ Unhandled error in /predict-emotion route: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': f'An unexpected server error occurred: {str(e)}'}), 500

# --- Placeholder for RAG ---
@app.route("/")
def index():
    return jsonify({"message": "Speech Emotion Recognition API (ehcalabres) is running!"})

# (You can add your RAG chatbot routes and functions here as well if needed)

if __name__ == "__main__":
    if ser_model_ehcalabres and ser_feature_extractor:
        print("🚀 Starting Flask development server for SER (ehcalabres)...")
        app.run(host='0.0.0.0', port=5001, debug=True) # Use a specific port
    else:
        print("🔴 Critical SER components (ehcalabres model or feature extractor) failed to load. Flask app may not function correctly.", file=sys.stderr)