import { detectDeepfake, fetchExplanation } from './api.js';

const images = ['image/jpeg', 'image/png', 'image/webp', 'image/gif'];
const videos = ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm', 'video/mkv', 'video/x-matroska'];
export const acceptedTypes = [...images, ...videos].join(',');

export function validateUpload(file) {
  const limit = images.includes(file.type) ? 20 : videos.includes(file.type) ? 500 : 0;
  if (!limit) return 'Unsupported file format.';
  if (!file.size) return 'The file is empty.';
  if (file.size > limit * 1024 * 1024) return 'File exceeds ' + limit + ' MB.';
  return null;
}

export async function analyzeUpload(file, signal, update) {
  update({ status: 'analyzing', error: null, result: null, explaining: false });
  let result;
  try {
    result = await detectDeepfake(file, signal);
  } catch (error) {
    if (!signal.aborted) update({ status: 'error', error: error.message || 'Analysis failed.' });
    return;
  }
  if (signal.aborted) return;
  update({ status: result.verdict, result, explaining: !result.explanation });
  if (result.explanation) return;

  const type = file.type.startsWith('video/') ? 'video' : 'image';
  const explanation = await fetchExplanation(type, result.technical, signal);
  if (!signal.aborted) update({ result: { ...result, explanation }, explaining: false });
}
