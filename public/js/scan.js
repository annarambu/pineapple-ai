// -----------------------------
// INITIAL VARIABLES
// -----------------------------
let model;

// DOM elements
const video = document.getElementById("camera");
const resultText = document.getElementById("result");
const timeText = document.getElementById("time");
const uploadInput = document.getElementById("uploadInput");
const preview = document.getElementById("preview");

// -----------------------------
// FIREBASE CONFIGURATION
// -----------------------------
import { initializeApp } from "https://www.gstatic.com/firebasejs/11.0.1/firebase-app.js";
import { 
  getFirestore, 
  collection, 
  addDoc, 
  serverTimestamp 
} from "https://www.gstatic.com/firebasejs/11.0.1/firebase-firestore.js";

const firebaseConfig = {
  apiKey: "AIzaSyDhQbE5ccULbWsJ09vVgwaXY2op-GP2sMA",
  authDomain: "pineapple-ai-e9745.firebaseapp.com",
  projectId: "pineapple-ai-e9745",
  storageBucket: "pineapple-ai-e9745.firebasestorage.app",
  messagingSenderId: "234736361393",
  appId: "1:234736361393:web:910f8350cf0e84319ca790"
};

const app = initializeApp(firebaseConfig);
const db = getFirestore(app);

// -----------------------------
// START CAMERA
// -----------------------------
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ 
      video: { facingMode: "environment" }
    });
    video.srcObject = stream;
  } catch (err) {
    alert("Camera permission denied");
  }
}

// -----------------------------
// LOAD MODEL
// -----------------------------
async function loadModel() {
  try {
    model = await tf.loadLayersModel("./model/model.json");
    const warm = tf.zeros([1, 224, 224, 3]);
    model.predict(warm);
    warm.dispose();
  } catch (err) {
    alert("Model failed to load");
  }
}

// -----------------------------
// IMAGE PROCESSING
// -----------------------------
function processImage(img) {
  return tf.tidy(() => {
    return tf.browser.fromPixels(img)
      .resizeNearestNeighbor([224, 224])
      .toFloat()
      .div(255)
      .expandDims(0);
  });
}

// -----------------------------
// CAMERA SCAN
// -----------------------------
async function scanFromCamera() {
  if (!model) return alert("Model is loading...");
  const t0 = performance.now();

  const tensor = processImage(video);
  const prediction = await model.predict(tensor).data();
  const t1 = performance.now();

  tensor.dispose();

  showResult(prediction, t1 - t0);
}

// -----------------------------
// UPLOAD SCAN
// -----------------------------
async function scanFromUpload() {
  if (!preview.src) return alert("Upload image first!");
  if (!model) return alert("Model is loading...");

  const t0 = performance.now();

  const tensor = processImage(preview);
  const prediction = await model.predict(tensor).data();
  const t1 = performance.now();

  tensor.dispose();

  showResult(prediction, t1 - t0);
}

// -----------------------------
// SHOW RESULT
// -----------------------------
function showResult(pred, time) {
  const labels = ["Unripe", "Ripe", "Overripe"];
  const arr = Array.from(pred);

  const max = Math.max(...arr);
  const index = arr.indexOf(max);

  const result = labels[index];
  const confidence = (max * 100).toFixed(2);

  resultText.textContent = `Result: ${result} (${confidence}%)`;
  timeText.textContent = `Processing Time: ${Math.round(time)} ms`;

  savePrediction(result, time);
}

// -----------------------------
// SAVE FIRESTORE
// -----------------------------
async function savePrediction(classification, durationMs) {
  await addDoc(collection(db, "pineapple_predictions"), {
    classification,
    duration: durationMs,
    createdAt: serverTimestamp()
  });
}

// -----------------------------
// UPLOAD HANDLER — FIXED
// -----------------------------
if (uploadInput) {
  uploadInput.addEventListener("change", function(e) {
    const file = e.target.files[0];
    if (!file) return;

    if (!file.type.startsWith('image/'))
      return alert("Upload valid image");

    if (file.size > 10 * 1024 * 1024)
      return alert("Max file 10MB");

    const reader = new FileReader();
    reader.onload = function(ev) {
      preview.src = ev.target.result;
      preview.style.display = "block";
      preview.classList.add("show");
    };
    reader.readAsDataURL(file);
  });
}

// -----------------------------
// BUTTON EVENTS
// -----------------------------
document.getElementById("scanBtn").addEventListener("click", scanFromCamera);
document.getElementById("uploadScanBtn").addEventListener("click", scanFromUpload);

// -----------------------------
// INIT
// -----------------------------
async function initApp() {
  await startCamera();
  await loadModel();
}

document.addEventListener("DOMContentLoaded", initApp);
