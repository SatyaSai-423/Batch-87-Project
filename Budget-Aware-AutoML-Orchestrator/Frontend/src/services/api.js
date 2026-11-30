import axios from 'axios';

const API_BASE_URL = 'http://127.0.0.1:8000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 600000,
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const message = error.response?.data?.detail || error.message || 'Network error';
    return Promise.reject(new Error(message));
  }
);

export async function uploadDataset(file, onProgress) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await apiClient.post('/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: onProgress
      ? (e) => {
          if (e.total) onProgress(Math.min(100, Math.round((e.loaded * 100) / e.total)));
        }
      : undefined,
  });
  return response.data;
}

export async function preprocessDataset(data) {
  const response = await apiClient.post('/preprocess', data);
  return response.data;
}

export async function trainDataset(data) {
  const response = await apiClient.post('/train', data);
  return response.data;
}

export async function getHistory() {
  const response = await apiClient.get('/history');
  return response.data;
}

export { API_BASE_URL };
export default apiClient;
