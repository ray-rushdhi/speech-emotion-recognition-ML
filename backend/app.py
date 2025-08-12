import pandas as pd 
import matplotlib 
matplotlib.use('Agg')
import numpy as np 
import tensorflow as tf
import os,time,librosa,warnings,glob
import regex as re
import queue
import sounddevice as sd
from scipy.io.wavfile import write as wav_write, read as wav_read
from sklearn.metrics import confusion_matrix,classification_report
import librosa.display
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.layers import Dense,Input,Add,Flatten,Dropout,Activation,AveragePooling1D,Conv1D
from keras.models import Model,Sequential,load_model
from keras.optimizers import Adam
from keras.callbacks import LearningRateScheduler,EarlyStopping,ReduceLROnPlateau,ModelCheckpoint
from base64 import b64decode
from IPython.display import Audio,HTML
from scipy.io.wavfile import read as wav_read
import io
import ffmpeg
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from itertools import cycle
import os
import time 
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from pydub import AudioSegment
from flask_cors import CORS


from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.text_splitter import CharacterTextSplitter
import uuid
from chromadb.config import Settings 


from flask import Flask, request, jsonify
import soundfile as sf
import io
warnings.filterwarnings("ignore")


def calc_time(func):
  def inner(*args, **kwargs):
    st = time.time()
    result = func(*args,**kwargs)
    end = time.time()-st
    print("Total time required: {:.3f} ms".format(end * 1000))
    return result
  return inner

def noise(data):
  noise_amp = 0.035*np.random.uniform()*np.amax(data)
  data = data + noise_amp*np.random.normal(size=data.shape[0])
  return data

def stretch(data, rate=0.8):
    return librosa.effects.time_stretch(data, rate=rate)

def shift(data):
  shift_range = int(np.random.uniform(low=-5, high = 5)*1000)
  return np.roll(data, shift_range)

def pitch(data, sampling_rate, pitch_factor=0.7):
  return librosa.effects.pitch_shift(data, sr=sampling_rate, n_steps=pitch_factor)

def extract_features(data,sample_rate):  
  
  result = np.array([])
  zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
  result = np.hstack((result, zcr)) 

  stft = np.abs(librosa.stft(data))
  chroma_stft = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
  result = np.hstack((result, chroma_stft))
  
  mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, mfcc))
  
  rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
  result = np.hstack((result, rms)) 
  
  mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, mel)) 

  rollof = np.mean(librosa.feature.spectral_rolloff(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, rollof))

  centroid = np.mean(librosa.feature.spectral_centroid(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, centroid))

  contrast = np.mean(librosa.feature.spectral_contrast(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, contrast))

  bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, bandwidth))

  tonnetz = np.mean(librosa.feature.tonnetz(y=data, sr=sample_rate).T, axis=0)
  result = np.hstack((result, tonnetz))

  return result

def get_features(path):
  data, sample_rate = librosa.load(path, duration=2.5, offset=0.6)
    
  res1 = extract_features(data,sample_rate)
  result = np.array(res1)
    
  noise_data = noise(data)
  res2 = extract_features(noise_data,sample_rate)
  result = np.vstack((result, res2))
    
  new_data = stretch(data)
  data_stretch_pitch = pitch(new_data, sample_rate)
  res3 = extract_features(data_stretch_pitch,sample_rate)
  result = np.vstack((result, res3))
    
  return result

def plotgraph(history):
  plt.figure(figsize=[8,6])
  plt.plot(history.history['loss'],'firebrick',linewidth=3.0)
  plt.plot(history.history['accuracy'],'turquoise',linewidth=3.0)
  plt.legend(['Training loss','Training Accuracy'],fontsize=18)
  plt.xlabel('Epochs ',fontsize=16)
  plt.ylabel('Loss and Accuracy',fontsize=16)
  plt.title('Loss Curves and Accuracy Curves',fontsize=16)

def additional_preprocess(filepath):
  df = pd.read_csv(filepath)
  print("\nlabels or emotions present in dataset\n",df["Label"].unique())
  df["Label"] = df["Label"].str.replace("sadness", "sad", case = True)
  df["Label"] = df["Label"].str.replace("happiness", "happy", case = True)
  df["Label"] = df["Label"].str.replace("Fear", "fear", case = True)
  df["Label"] = df["Label"].str.replace("Sad", "sad", case = True)
  df["Label"] = df["Label"].str.replace("Pleasant_surprise", "surprise", case = True)
  df["Label"] = df["Label"].str.replace("pleasant_surprised", "surprise", case = True)
  df["Label"] = df["Label"].str.replace("surprised", "surprise", case = True)
  df["Label"] = df["Label"].str.replace("fearful", "fear", case = True)
  df["Label"] = df["Label"].str.replace("anger", "angry", case = True)

  print("\nUnique count of labels or emotions\n",df["Label"].value_counts())
  df.drop((np.where(df['Label'].isin(["surprise","calm"]))[0]), inplace = True)
  print("\nUnique count of labels or emotions after dropping selected labels\n",df["Label"].value_counts())
  print("\nlength of the total data is {}".format(len(df)))
  return df

@calc_time
def audio_features_final():
  df = additional_preprocess("Audio_features_All_pr.csv")
  
  data=df[df.columns[0:-1]].values
  encoder = OneHotEncoder()
  label=df["Label"].values
  label = encoder.fit_transform(np.array(label).reshape(-1,1)).toarray()
  scaler = MinMaxScaler()
  data=scaler.fit_transform(data)
  x_train, x_test, y_train, y_test = train_test_split(data, label, test_size=0.20, random_state=42,shuffle=True)
  x_test, x_val, y_test, y_val = train_test_split(x_test, y_test, test_size=0.50, random_state=42, shuffle=True)
  print("\nlength of train data is {}, test data is {} and validation set is {}".format(len(x_train),len(x_test),len(x_val))) 
  print("\n shape of train features and label is {}".format(x_train.shape, y_train.shape))
  print("\n shape of test features and label is {}".format(x_test.shape, y_test.shape))
  print("\n shape of validation features and label is {}".format(x_val.shape,y_val.shape))
  return x_train, x_test, y_train, y_test, x_val, y_val, encoder

def get_audio(samplerate=22050, channels=1, dtype='float32'):
    """Records audio from the default microphone until Enter is pressed."""
    q = queue.Queue()

    def callback(indata, frames, time, status):
        """This is called (from a separate thread) for each audio block."""
        if status:
            print(status, file=sys.stderr) 
        q.put(indata.copy())

    print(f"\n🎙️ Recording at {samplerate} Hz (Press ENTER to stop)...")
    try:
        with sd.InputStream(samplerate=samplerate, channels=channels, dtype=dtype, callback=callback):
            input() 
    except Exception as e:
        print(f"🔴 Error during recording: {e}")
        print("   Please ensure you have a working microphone and granted permissions.")
        return None, None

    print("⏹️ Recording finished.")

    recording_blocks = []
    while True:
        try:
            data = q.get_nowait()
            recording_blocks.append(data)
        except queue.Empty:
            break

    if not recording_blocks:
        print("⚠️ Warning: No audio data was captured.")
        return None, None

    recording_data = np.concatenate(recording_blocks, axis=0)
    duration = len(recording_data) / samplerate
    print(f"   Recorded {len(recording_data)} samples ({duration:.2f} seconds).")

    if recording_data.ndim > 1 and recording_data.shape[1] == 1:
        recording_data = recording_data.flatten()
        print(f"   Audio data flattened to shape: {recording_data.shape}")

    return recording_data, samplerate

def get_features_recorded(data,sr): 

  res1 = extract_features(data,sr)
  result = np.array(res1)
  
  noise_data = noise(data)
  res2 = extract_features(noise_data,sr)
  result = np.vstack((result, res2))
    
  new_data = stretch(data)
  data_stretch_pitch = pitch(new_data, sr)
  res3 = extract_features(data_stretch_pitch,sr)
  result = np.vstack((result, res3))
  
  return result


@calc_time
def test_realtime(audio, sr, encoder):
    output_dir = 'Audiofiles/realtimetested'
    os.makedirs(output_dir, exist_ok=True)

    res_model = load_model("emotion-recognition.hdf5")

    files = [file for file in glob.glob(os.path.join(output_dir, "*.npy"))]

    audio_file_path = os.path.join(output_dir, f'audiorec{len(files)}.npy')
    np.save(audio_file_path, audio)

    plt.figure(figsize=(5, 5))
    plt.plot(audio)
    plt.savefig(os.path.join(output_dir, f'audiorec{len(files)}.png'))
    plt.close()

    audio = audio.astype('float')

    feature = get_features_recorded(audio, sr)

    scaler = MinMaxScaler()
    feature = scaler.fit_transform(feature)

    label = res_model.predict(feature)

    label_predicted = encoder.inverse_transform(label)
    predicted = str(label_predicted[0])
    print(f"\n🎯 The Emotion Predicted For Recorded Audio is: {predicted}")

    df = pd.DataFrame(index=range(0, 3), columns=['path', 'label', 'audio'])
    for i in range(0, 3):
        df["path"][i] = audio_file_path
        df["label"][i] = str(label_predicted[i])
        df["audio"][i] = feature[i]

    csv_file_path = os.path.join(output_dir, 'real_time_predicted_audio_features.csv')
    df.to_csv(csv_file_path, mode='a', index=False)

    if label_predicted is not None and len(label_predicted) > 0 and \
       isinstance(label_predicted[0], (list, np.ndarray)) and len(label_predicted[0]) > 0:
        clean_predicted_emotion = str(label_predicted[0][0]) # Gets 'neutral' from [['neutral']]
    else:
        clean_predicted_emotion = "unknown" # Fallback

    print(f"\n🎯 The Clean Predicted Emotion is: {clean_predicted_emotion}")

    return clean_predicted_emotion


app = Flask(__name__)
CORS(app)

@app.route('/predict-emotion', methods=['POST'])
def predict_emotion():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        audio_blob = io.BytesIO(file.read())

        x_train, x_test, y_train, y_test, x_val, y_val, encoder = audio_features_final()

        # Decode using pydub
        audio_segment = AudioSegment.from_file(audio_blob)
        samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)

        if audio_segment.channels == 2:
            samples = samples.reshape((-1, 2))
            samples = samples.mean(axis=1)

        sr = audio_segment.frame_rate
        audio_data = samples

        emotion_label = test_realtime(audio_data, sr, encoder) 

        emotion_responses = {
            'neutral': "You seem to be doing great. Keep going!",
            'happy': "Keep it up! You sound happy and positive!",
            'angry': "You seem down. Want to talk to our chatbot for some support?",
            'sad': "You seem down. The chatbot is here if you need someone to talk to.",
            'fear': "It sounds like you're feeling uneasy. Our chatbot can help you feel more at ease.",
            'disgust': "That’s a tough emotion. Chat with our assistant if you’d like to feel better.",
            'unknown': "We couldn't clearly classify the emotion. How are you feeling?"
        }

        print(f"\nThe Predicted Emotionsss is: {emotion_label}")


        message = emotion_responses.get(emotion_label.lower(), emotion_responses['unknown'])

        print(f"\nThe Message is: {message}")

        return jsonify({'message': message})

    except Exception as e:
        import traceback
        print("❌ Error:", str(e))
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    


@app.route('/predict-emotion-from-file', methods=['POST'])
def predict_emotion_from_file():
    try:
        if 'audioFile' not in request.files: # Expecting the file under the key 'audioFile'
            return jsonify({'error': 'No audio file provided in "audioFile" field'}), 400
        
        uploaded_file = request.files['audioFile']

        if uploaded_file.filename == '':
            return jsonify({'error': 'No file selected for upload'}), 400


        print("⚠️ WARNING: Calling audio_features_final() per request in /predict-emotion-from-file. This is inefficient.")
        x_train, x_test, y_train, y_test, x_val, y_val, encoder_for_upload = audio_features_final() 

        audio_blob = io.BytesIO(uploaded_file.read())

        try:
            audio_segment = AudioSegment.from_file(audio_blob)
        except Exception as pydub_error:
            print(f"🔴 Pydub error processing uploaded file: {pydub_error}")
            return jsonify({'error': f'Could not process uploaded audio format: {pydub_error}'}), 415


        samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)

        if audio_segment.channels == 2: 
            samples = samples.reshape((-1, 2)).mean(axis=1)
        
        if audio_segment.sample_width == 2: 
            samples /= np.iinfo(np.int16).max

        sr = audio_segment.frame_rate
        audio_data_for_prediction = samples

        # predicted_emotion_string will be like "['neutral']" from test_realtime
        predicted_emotion_string = test_realtime(audio_data_for_prediction, sr, encoder_for_upload)
        
        # --- MODIFICATION HERE: Ensure dictionary keys match "['label']" format ---
        emotion_responses = {
            'neutral': "You seem to be doing great. Keep going!",
            'happy': "Keep it up! You sound happy and positive!",
            'angry': "You seem down. Want to talk to our chatbot for some support?",
            'sad': "You seem down. The chatbot is here if you need someone to talk to.",
            'fear': "It sounds like you're feeling uneasy. Our chatbot can help you feel more at ease.",
            'disgust': "That’s a tough emotion. Chat with our assistant if you’d like to feel better.",
            'unknown': "We couldn't clearly classify the emotion. How are you feeling?"
        }
        
        message = emotion_responses.get(predicted_emotion_string.lower(), emotion_responses['unknown'])


        return jsonify({
            'filename': uploaded_file.filename, 
            'predicted_emotion_raw_string': predicted_emotion_string, 
            'message': message
        })

    except Exception as e:
        import traceback
        print(f"❌ Error in /predict-emotion-from-file: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'An unexpected error occurred: {str(e)}'}), 500




    #     # Predict
    #     emotion = test_realtime(audio_data, sr, encoder)
    #     return jsonify({'emotion': emotion})
    
    # except Exception as e:
    #     import traceback
    #     print("❌ Error:", str(e))
    #     traceback.print_exc()
    #     return jsonify({'error': str(e)}), 500
    
##################################################################################################
##################################################################################################
###################################################################################################



try:
    llm_global = ChatOllama(model="mistral")
    embedding_model_global = OllamaEmbeddings(model='nomic-embed-text')
    print("Chatbot LLM and embedding models loaded globally.")
except Exception as e:
    print(f"Error loading global chatbot models: {e}")
    llm_global = None
    embedding_model_global = None
# --- End Global Model Loading ---


# --- RAG Function using Client with Settings ---
def process_input(question):
    model_local = ChatOllama(model="mistral")
    
    # ✅ Hardcoded URLs for your specific project
    urls_list = [
        "https://en.wikipedia.org/wiki/Remote_work",
        "https://www.psychologicalscience.org/observer/remote-benefits"
    ]
    
    docs = [WebBaseLoader(url).load() for url in urls_list]
    docs_list = [item for sublist in docs for item in sublist]
    
    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(chunk_size=7500, chunk_overlap=100)
    doc_splits = text_splitter.split_documents(docs_list)

    embedding_model = OllamaEmbeddings(model='nomic-embed-text')
    unique_collection = f"rag-chroma-{uuid.uuid4()}"
    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        collection_name=unique_collection,
        embedding=embedding_model,
        persist_directory="./chroma_db"
    )

    retriever = vectorstore.as_retriever()

    after_rag_template = """Answer the question based only on the following context:
    {context}
    Question: {question}
    """
    after_rag_prompt = ChatPromptTemplate.from_template(after_rag_template)
    after_rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | after_rag_prompt
        | model_local
        | StrOutputParser()
    )
    return after_rag_chain.invoke(question)



# --- Flask Routes (Remain the same) ---
@app.route("/")
def index():
    return jsonify({"message": "Chatbot API is running!"})

@app.route("/chat", methods=["POST"])
def chat_with_rag():
    if not llm_global or not embedding_model_global:
        return jsonify({"error": "Chatbot service is unavailable due to model loading issues."}), 503

    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    question = data['question']
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Question must be a non-empty string"}), 400

    try:
        answer = process_input(question)
        return jsonify({"answer": answer})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500


if __name__ == "__main__":
    print("Starting Flask development server...")
    app.run(host='0.0.0.0', port=5000, debug=True)

# --- END OF FILE app.py (Option 2: Client with Settings) ---



