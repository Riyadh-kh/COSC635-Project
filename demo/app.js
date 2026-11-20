// Photos and gallery embeddings last for this browser session only.
const $ = (id) => document.getElementById(id);
const gallery = [];
let backend = { ready: false, message: 'Connecting to the local server…' };
let probe = null;
let stream = null;
let identityPhoto = null;
let matching = false;
let revision = 0;
let monitoring = false;
let analyzingFrame = false;
let monitorGeneration = 0;
let monitorTimer;
let toastTimer;
let photoFaces = [];
let cameraFaces = [];

function notify(message) {
  $('toast').textContent = message;
  $('toast').classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('visible'), 4500);
}

async function api(route, data) {
  const response = await fetch(`/api/${route}`, data ? {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  } : { cache: 'no-store' });
  let result;
  try { result = await response.json(); }
  catch { throw new Error('Start the demo with python demo/server.py, rather than the static preview server.'); }
  if (!response.ok) throw new Error(result.error || 'The request could not be completed.');
  return result;
}

function setResult(eyebrow, title, description, state = '') {
  $('result-eyebrow').textContent = eyebrow;
  $('result-title').textContent = title;
  $('result-description').textContent = description;
  $('result-card').className = `result-card ${state}`;
  $('match-list').replaceChildren();
}

function updateControls() {
  $('gallery-count').textContent = gallery.length;
  $('gallery-empty').hidden = gallery.length > 0;
  $('find-match').disabled = matching || !backend.ready || !probe || !gallery.length;
  $('match-button-label').textContent = matching ? 'Matching…' : 'Find match';
  $('monitor-camera').disabled = !backend.ready || !gallery.length;
  $('threshold').disabled = !$('unknown-filter').checked;
  if (matching) $('workflow-hint').textContent = 'Aligning faces and comparing embeddings…';
  else if (!backend.ready) $('workflow-hint').textContent = 'Inputs can be prepared while the model is offline.';
  else if (!gallery.length) $('workflow-hint').textContent = 'Add a gallery identity to begin.';
  else if (!probe) $('workflow-hint').textContent = 'Gallery ready. Add a probe image.';
  else $('workflow-hint').textContent = `${gallery.length} ${gallery.length === 1 ? 'identity' : 'identities'} ready for comparison.`;
}

function resetComparison() {
  revision++;
  photoFaces = [];
  cameraFaces = [];
  $('photo-detections').replaceChildren();
  $('camera-detections').replaceChildren();
  if (!gallery.length) {
    stopMonitoring();
    setResult('MATCH RESULT', 'Waiting for your gallery', 'Add a name and one reference photo to begin.');
  } else if (!backend.ready) {
    setResult('MODEL OFFLINE', 'Your references are saved.', 'They will be enrolled when you run a match with the model connected.');
  } else if (!probe) {
    setResult('GALLERY READY', 'Now, change the perspective.', 'Upload a probe or capture a photo from your camera.');
  } else {
    setResult('INPUTS READY', 'Ready to find a familiar face.', 'Run a match to detect, align and compare the faces in your photo.', 'ready');
  }
  $('image-caption').textContent = 'PHOTO LOADED · NOT YET ANALYZED';
  updateControls();
}

async function checkBackend() {
  let next;
  try { next = await api('status'); }
  catch { next = { ready: false, message: 'Start python demo/server.py to connect the local model.' }; }
  const changed = backend.ready !== next.ready || backend.model_id !== next.model_id;
  backend = next;
  $('model-status').textContent = backend.ready ? `Ready · ${backend.device}` : 'Model offline';
  $('model-dot').classList.toggle('amber', !backend.ready);
  $('connection-label').textContent = backend.ready ? 'Local inference' : 'Setup pending';
  $('connection-dot').classList.toggle('amber', !backend.ready);
  $('backend-message').textContent = backend.message;
  $('backend-message').title = backend.message;
  if (!monitoring) $('camera-caption').textContent = backend.ready ? 'CAMERA READY · START RECOGNITION OR TAKE A PHOTO' : 'CAMERA PREVIEW · MODEL OFFLINE';
  if (!backend.ready) stopMonitoring();
  if (changed) { renderGallery(false); resetComparison(); }
  updateControls();
  setTimeout(checkBackend, 5000);
}

function readPhoto(file) {
  return new Promise((resolve, reject) => {
    if (!file || !file.type.startsWith('image/')) { reject(new Error('Please choose an image file.')); return; }
    const reader = new FileReader();
    reader.onload = () => {
      const image = new Image();
      image.onload = () => resolve({ src: reader.result, name: file.name, width: image.naturalWidth, height: image.naturalHeight });
      image.onerror = () => reject(new Error('This image could not be opened. Try a JPG or PNG.'));
      image.src = reader.result;
    };
    reader.onerror = () => reject(new Error('This image could not be read.'));
    reader.readAsDataURL(file);
  });
}

async function photoForApi(photo) {
  // Preserve small images, especially prepared 120×120 PNGs, without recompression.
  if (Math.max(photo.width, photo.height) <= 1600) return photo.src;
  const image = new Image();
  image.src = photo.src;
  await image.decode();
  const scale = 1600 / Math.max(photo.width, photo.height);
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(photo.width * scale);
  canvas.height = Math.round(photo.height * scale);
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', .92);
}

function showProbe(photo) {
  probe = photo;
  $('probe-image').src = photo.src;
  $('probe-image').alt = `Probe: ${photo.name}`;
  $('probe-details').textContent = `${photo.name} · ${photo.width} × ${photo.height}`;
  $('probe-aligned').checked = false;
  $('upload-empty').hidden = true;
  ['probe-image', 'replace-photo', 'image-caption'].forEach(id => $(id).hidden = false);
  resetComparison();
}
async function uploadProbe(file) {
  try { showProbe(await readPhoto(file)); }
  catch (error) { notify(error.message); }
}
$('upload-probe').onclick = () => $('probe-file').click();
$('probe-file').onchange = async (event) => {
  if (event.target.files[0]) await uploadProbe(event.target.files[0]);
  event.target.value = '';
};
$('replace-photo').onclick = () => {
  probe = null;
  $('probe-image').removeAttribute('src');
  ['probe-image', 'replace-photo', 'image-caption'].forEach(id => $(id).hidden = true);
  $('upload-empty').hidden = false;
  $('probe-details').textContent = 'No image selected';
  resetComparison();
};
$('probe-aligned').onchange = resetComparison;
const dropZone = $('drop-zone');
['dragenter', 'dragover'].forEach(name => dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  dropZone.classList.add('drag-over');
}));
dropZone.addEventListener('dragleave', (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('drag-over');
});
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('drag-over');
  if (event.dataTransfer.files[0]) uploadProbe(event.dataTransfer.files[0]);
});

function renderGallery(reset = true) {
  $('gallery-list').replaceChildren();
  gallery.forEach((person, index) => {
    const card = document.createElement('article');
    card.className = 'gallery-person';
    const photo = document.createElement('img');
    photo.src = person.thumbnail || person.photo.src;
    photo.alt = `${person.name} reference`;
    const details = document.createElement('div');
    const name = document.createElement('h3');
    name.textContent = person.name;
    const caption = document.createElement('p');
    caption.textContent = person.modelId === backend.model_id && person.embedding ? 'FACE ENROLLED' : 'REFERENCE LOADED';
    details.append(name, caption);
    const remove = document.createElement('button');
    remove.className = 'icon-button';
    remove.setAttribute('aria-label', `Remove ${person.name}`);
    remove.innerHTML = '<svg><use href="#i-close"/></svg>';
    remove.onclick = () => { gallery.splice(index, 1); renderGallery(); };
    card.append(photo, details, remove);
    $('gallery-list').append(card);
  });
  if (reset) resetComparison();
}
async function enrollPerson(person) {
  if (person.embedding && person.modelId === backend.model_id) return;
  const result = await api('enroll', { image: await photoForApi(person.photo), aligned: person.aligned });
  person.embedding = result.embedding;
  person.modelId = result.model_id;
  person.thumbnail = result.thumbnail;
}
$('add-identity').onclick = () => {
  identityPhoto = null;
  $('identity-form').reset();
  $('identity-preview').hidden = true;
  $('identity-preview').removeAttribute('src');
  $('identity-placeholder').hidden = false;
  $('identity-dialog').showModal();
};
$('close-dialog').onclick = () => $('identity-dialog').close();
$('identity-dialog').onclick = (event) => {
  if (event.target === $('identity-dialog')) {
    const box = event.target.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) event.target.close();
  }
};
$('identity-file').onchange = async (event) => {
  if (!event.target.files[0]) return;
  try {
    identityPhoto = await readPhoto(event.target.files[0]);
    $('identity-preview').src = identityPhoto.src;
    $('identity-preview').hidden = false;
    $('identity-placeholder').hidden = true;
  } catch (error) { notify(error.message); }
};
$('identity-form').onsubmit = async (event) => {
  event.preventDefault();
  const name = $('identity-name').value.trim();
  if (!name) { $('identity-name').focus(); return; }
  if (!identityPhoto) { notify('Choose a reference photo first.'); return; }
  const person = { id: crypto.randomUUID(), name, photo: identityPhoto, aligned: $('identity-aligned').checked };
  $('identity-submit').disabled = true;
  $('identity-submit-label').textContent = backend.ready ? 'Enrolling…' : 'Adding…';
  try {
    if (backend.ready) await enrollPerson(person);
    gallery.push(person);
    renderGallery();
    $('identity-dialog').close();
    notify(`${name} ${person.embedding ? 'enrolled' : 'saved — enrollment will run when the model is ready'}.`);
  } catch (error) { notify(error.message); }
  finally {
    $('identity-submit').disabled = false;
    $('identity-submit-label').textContent = 'Add to gallery';
  }
};

function threshold() {
  if (!$('unknown-filter').checked) return null;
  const value = $('threshold').valueAsNumber;
  if (!Number.isFinite(value) || value < -1 || value > 1) throw new Error('Enter a cosine threshold between -1 and 1.');
  return value;
}
$('unknown-filter').onchange = resetComparison;
$('threshold').onchange = resetComparison;
async function comparePhoto(photo, aligned) {
  const people = [...gallery];
  for (const person of people) await enrollPerson(person);
  renderGallery(false);
  return api('match', {
    image: await photoForApi(photo), aligned, threshold: threshold(),
    gallery: people.map(person => ({ id: person.id, name: person.name, embedding: person.embedding, model_id: person.modelId })),
  });
}

function displayMatches(result) {
  if (!result.faces.length) {
    setResult('NO FACE DETECTED', 'Try a clearer view.', 'No face was found in this frame. Move closer or improve the lighting.', 'pending');
    return;
  }
  const unknown = result.faces.some(face => face.state === 'unknown');
  const first = result.faces[0];
  let title = `${result.faces.length} faces compared`;
  if (result.faces.length === 1) {
    title = first.state === 'unknown' ? 'Unrecognized person' : first.state === 'recognized' ? `Recognized: ${first.matches[0].name}` : `Closest match: ${first.matches[0].name}`;
  }
  const note = result.threshold === null ? 'Cosine ranking. Unknown-person filter is off.' : `Demo threshold ${result.threshold.toFixed(2)} · uncalibrated.`;
  setResult(unknown ? 'REVIEW REQUIRED' : 'COMPARISON COMPLETE', title, `${note} ${Math.round(result.processing_ms)} ms processing; ${Math.round(result.model_ms)} ms in FaceMoE.`, unknown ? 'unknown' : 'ready');
  for (const face of result.faces) {
    const item = document.createElement('article');
    item.className = `face-result ${face.state}`;
    const image = document.createElement('img');
    image.src = face.thumbnail;
    image.alt = 'Aligned probe face';
    const details = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = face.state === 'unknown' ? 'Unrecognized person' : face.matches[0].name;
    const score = document.createElement('span');
    score.textContent = `Cosine ${face.matches[0].cosine.toFixed(3)} · ${face.state === 'candidate' ? 'nearest candidate' : face.state}`;
    details.append(name, score);
    if (face.matches.length > 1) {
      const next = document.createElement('small');
      next.textContent = face.matches.slice(1, 3).map(match => `${match.name}: ${match.cosine.toFixed(3)}`).join(' / ');
      details.append(next);
    }
    item.append(image, details);
    $('match-list').append(item);
  }
}

// Detector coordinates are normalized, then fitted to the visible image/video.
function drawFaces(layerId, faces, media) {
  const layer = $(layerId);
  layer.replaceChildren();
  const width = media.naturalWidth || media.videoWidth;
  const height = media.naturalHeight || media.videoHeight;
  if (!width || !height) return;
  const scale = Math.min(layer.clientWidth / width, layer.clientHeight / height);
  const offsetX = (layer.clientWidth - width * scale) / 2;
  const offsetY = (layer.clientHeight - height * scale) / 2;
  for (const face of faces) {
    const [x, y, w, h] = face.box;
    const box = document.createElement('div');
    box.className = `face-box ${face.state}`;
    box.style.left = `${offsetX + x * width * scale}px`;
    box.style.top = `${offsetY + y * height * scale}px`;
    box.style.width = `${w * width * scale}px`;
    box.style.height = `${h * height * scale}px`;
    const label = document.createElement('span');
    label.textContent = `${face.state === 'unknown' ? 'Unrecognized' : face.matches[0].name} · ${face.matches[0].cosine.toFixed(3)}`;
    if (offsetY + y * height * scale < 24) label.className = 'inside';
    box.append(label);
    layer.append(box);
  }
}
window.addEventListener('resize', () => {
  drawFaces('photo-detections', photoFaces, $('probe-image'));
  drawFaces('camera-detections', cameraFaces, $('camera-video'));
});
$('find-match').onclick = async () => {
  const currentRevision = revision;
  matching = true;
  updateControls();
  setResult('COMPARING FACES', 'Looking for the familiar…', 'Running face alignment and FaceMoE inference.');
  try {
    const result = await comparePhoto(probe, $('probe-aligned').checked);
    if (currentRevision !== revision) return;
    photoFaces = result.faces;
    drawFaces('photo-detections', photoFaces, $('probe-image'));
    $('image-caption').textContent = `${result.faces.length} FACE${result.faces.length === 1 ? '' : 'S'} ANALYZED · ${Math.round(result.processing_ms)} MS`;
    displayMatches(result);
  } catch (error) {
    if (currentRevision === revision) setResult('MATCH UNAVAILABLE', 'Could not complete this match.', error.message, 'pending');
  } finally { matching = false; updateControls(); }
};

function stopMonitoring() {
  monitoring = false;
  monitorGeneration++;
  clearTimeout(monitorTimer);
  $('monitor-camera').textContent = 'Start recognition';
  $('monitor-camera').classList.remove('monitoring');
  $('camera-caption').textContent = backend.ready ? 'CAMERA READY · START RECOGNITION OR TAKE A PHOTO' : 'CAMERA PREVIEW · MODEL OFFLINE';
  cameraFaces = [];
  $('camera-detections').replaceChildren();
}
function stopCamera() {
  stopMonitoring();
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  $('camera-video').srcObject = null;
  ['camera-video', 'camera-caption', 'stop-camera', 'capture-frame', 'monitor-camera'].forEach(id => $(id).hidden = true);
  $('camera-empty').hidden = false;
  $('camera-live-label').textContent = 'CAM_01 / STANDBY';
  $('camera-details').textContent = 'Requests up to 1280 × 720';
  document.querySelector('.camera-stage').classList.remove('is-live');
}
function switchTab(mode) {
  const isPhoto = mode === 'photo';
  ['photo', 'camera'].forEach(tab => {
    const selected = tab === mode;
    $(`${tab}-tab`).classList.toggle('active', selected);
    $(`${tab}-tab`).setAttribute('aria-selected', selected);
    $(`${tab}-tab`).tabIndex = selected ? 0 : -1;
    $(`${tab}-panel`).hidden = !selected;
  });
  $('input-heading').innerHTML = isPhoto ? '01 <span>Your probe image</span>' : '01 <span>Your camera feed</span>';
  $('source-label').textContent = isPhoto ? 'JPG, PNG OR WEBP' : 'LOCAL CAMERA';
  $('find-match').hidden = !isPhoto;
  if (isPhoto) stopCamera();
}
$('photo-tab').onclick = () => switchTab('photo');
$('camera-tab').onclick = () => switchTab('camera');
document.querySelector('.tabs').onkeydown = (event) => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
  event.preventDefault();
  const mode = event.key === 'Home' ? 'photo' : event.key === 'End' ? 'camera' : $('photo-tab').getAttribute('aria-selected') === 'true' ? 'camera' : 'photo';
  switchTab(mode);
  $(`${mode}-tab`).focus();
};
async function startCamera() {
  if (stream || $('start-camera').disabled) return;
  if (!navigator.mediaDevices?.getUserMedia) { notify('Camera access needs localhost or HTTPS.'); return; }
  $('start-camera').disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
    if ($('camera-panel').hidden) { stopCamera(); return; }
    $('camera-video').srcObject = stream;
    await $('camera-video').play();
    ['camera-video', 'camera-caption', 'stop-camera', 'capture-frame', 'monitor-camera'].forEach(id => $(id).hidden = false);
    $('camera-empty').hidden = true;
    $('camera-live-label').textContent = 'CAM_01 / LIVE';
    document.querySelector('.camera-stage').classList.add('is-live');
    const settings = stream.getVideoTracks()[0].getSettings();
    $('camera-details').textContent = `${settings.width} × ${settings.height}`;
    updateControls();
  } catch { stopCamera(); notify('Camera unavailable. Check browser permission, or upload a photo.'); }
  finally { $('start-camera').disabled = false; }
}
$('start-camera').onclick = startCamera;
function takeProbePhoto() { switchTab('camera'); startCamera(); }
$('open-probe-camera').onclick = takeProbePhoto;
$('take-probe-photo').onclick = takeProbePhoto;
$('stop-camera').onclick = stopCamera;
function cameraPhoto(maxWidth = 1280) {
  const video = $('camera-video');
  if (!video.videoWidth) return null;
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, maxWidth / video.videoWidth);
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return { src: canvas.toDataURL('image/jpeg', .92), name: 'Camera capture.jpg', width: canvas.width, height: canvas.height };
}
$('capture-frame').onclick = () => {
  const photo = cameraPhoto();
  if (!photo) return;
  showProbe(photo);
  switchTab('photo');
  notify('Photo captured and selected as your probe.');
};
$('monitor-camera').onclick = () => {
  if (monitoring) { stopMonitoring(); return; }
  monitoring = true;
  const generation = ++monitorGeneration;
  $('monitor-camera').textContent = 'Pause recognition';
  $('monitor-camera').classList.add('monitoring');
  $('camera-caption').textContent = 'SAMPLED RECOGNITION · LAST ANALYZED FRAME';
  async function nextFrame() {
    if (!monitoring || generation !== monitorGeneration) return;
    if (analyzingFrame) { monitorTimer = setTimeout(nextFrame, 200); return; }
    const currentRevision = revision;
    try {
      const photo = cameraPhoto(960);
      if (!photo) { monitorTimer = setTimeout(nextFrame, 500); return; }
      analyzingFrame = true;
      const result = await comparePhoto(photo, false);
      if (!monitoring || generation !== monitorGeneration) return;
      if (currentRevision === revision) {
        cameraFaces = result.faces;
        drawFaces('camera-detections', cameraFaces, $('camera-video'));
        displayMatches(result);
      }
      // One request at a time: slow devices drop frames rather than queue work.
      monitorTimer = setTimeout(nextFrame, 500);
    } catch (error) {
      if (generation !== monitorGeneration) return;
      stopMonitoring();
      setResult('CAMERA MATCHING PAUSED', 'Could not analyze this frame.', error.message, 'pending');
    } finally {
      analyzingFrame = false;
    }
  }
  nextFrame();
};
window.addEventListener('pagehide', stopCamera);

resetComparison();
checkBackend();
