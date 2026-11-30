const input = document.querySelector("#image-input");
const dropzone = document.querySelector("#dropzone");
const preview = document.querySelector("#preview");
const emptyUpload = document.querySelector("#empty-upload");
const fileName = document.querySelector("#file-name");
const analyze = document.querySelector("#analyze");
const placeholder = document.querySelector("#result-placeholder");
const result = document.querySelector("#result");
const message = document.querySelector("#message");
let selectedFile = null;
let previewUrl = null;
let requestId = 0;

function chooseFile(file) {
  requestId += 1;
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  preview.hidden = true;
  preview.removeAttribute("src");
  emptyUpload.hidden = false;
  result.hidden = true;
  placeholder.hidden = false;
  analyze.disabled = true;
  analyze.firstElementChild.textContent = "Analyze image";
  fileName.textContent = "JPEG, PNG or WebP";
  message.textContent = "";
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    message.textContent = "Please choose a JPEG, PNG or WebP image.";
    return;
  }
  if (file.size === 0 || file.size > 10 * 1024 * 1024) {
    message.textContent = "Please choose a non-empty image no larger than 10 MB.";
    return;
  }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  emptyUpload.hidden = true;
  fileName.textContent = file.name;
  analyze.disabled = false;
}

input.addEventListener("change", () => chooseFile(input.files[0]));
for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  });
}
dropzone.addEventListener("drop", (event) => {
  input.value = "";
  chooseFile(event.dataTransfer.files[0]);
});

analyze.addEventListener("click", async () => {
  if (!selectedFile) return;
  const currentRequest = ++requestId;
  analyze.disabled = true;
  analyze.firstElementChild.textContent = "Analyzing...";
  message.textContent = "Analyzing image locally...";
  result.hidden = true;
  placeholder.hidden = true;
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": selectedFile.type },
      body: selectedFile,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Unable to analyze image.");
    if (currentRequest !== requestId) return;
    document.querySelector("#prediction").textContent = data.label;
    document.querySelector("#confidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;
    document.querySelector("#confidence-bar").style.width = `${data.confidence * 100}%`;
    document.querySelector("#overlay").src = data.overlay;
    document.querySelector("#explanation").textContent = data.has_attribution
      ? "Warmer areas show regions that supported this prediction. This is an explanation, not a segmentation mask."
      : "No positive Grad-CAM attribution was found for this prediction.";
    result.hidden = false;
    message.textContent = "";
  } catch (error) {
    if (currentRequest !== requestId) return;
    placeholder.hidden = false;
    message.textContent = error.message || "Unable to connect to the local server.";
  } finally {
    if (currentRequest === requestId) {
      analyze.disabled = false;
      analyze.firstElementChild.textContent = "Analyze image";
    }
  }
});
