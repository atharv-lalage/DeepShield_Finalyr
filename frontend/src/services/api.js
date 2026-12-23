// api.js — Frontend API service to communicate with the Deepfake Detection backend
const API_BASE_URL = "";

/**
 * Detect deepfakes in a media file (image or video)
 * @param {File} file - The file to analyze
 * @returns {Promise<Object>} - The analysis result
 */
export async function detectDeepfake(file, signal) {
  const formData = new FormData();
  formData.append("file", file);

  let endpoint = "/detect/image";
  if (file.type.startsWith("video/")) {
    endpoint = "/detect/video";
  }

  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      method: "POST",
      body: formData, signal,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `Server error: ${response.status}`);
    }

    const data = await response.json();
    return adaptBackendResponse(data);
  } catch (error) {
    if (!signal?.aborted) console.error("API Error:", error);
    throw error;
  }
}

/**
 * Fetch LLM Explanation separately
 * @param {string} mediaType - "image" or "video"
 * @param {Object} technicalResult - the technical result from backend
 * @returns {Promise<string>} - The explanation string
 */
export async function fetchExplanation(mediaType, technicalResult, signal) {
  try {
    const response = await fetch(`${API_BASE_URL}/detect/explain`, {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ media_type: mediaType, result: technicalResult }),
    });

    if (!response.ok) {
      return null;
    }

    const data = await response.json();
    return data.explanation;
  } catch (error) {
    if (!signal?.aborted) console.error("Explanation API Error:", error);
    return null;
  }
}

/**
 * Adapt backend response format to frontend UI format
 */
function adaptBackendResponse(data) {
  const { verdict, explanation, technical } = data;

  // Map backend labels to frontend labels
  let frontalLabel = verdict.label;
  if (verdict.label === 'uncertain') frontalLabel = 'suspicious';

  // Convert confidence to 0-100
  const confidencePercent = Math.round(verdict.confidence * 100);

  // Classification scores alone cannot locate manipulated pixels.
  const issues = Array.isArray(technical.issues) ? technical.issues : [];
  const regions = Array.isArray(technical.regions) ? technical.regions : [];

  return {
    verdict: frontalLabel,
    confidence: confidencePercent,
    fakeScore: data.media_type === "image" && Number.isFinite(verdict.fake_score)
      ? Math.round(verdict.fake_score * 1000) / 10 : null,
    explanation,
    issues,
    regions,
    technical
  };
}
