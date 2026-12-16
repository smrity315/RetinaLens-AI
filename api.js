/**
 * FUNDUS AI - Frontend API Service
 * Handles communication with the FastAPI backend.
 */

// Dev (npm run dev): talk to the local FastAPI server.
// Production build served by FastAPI itself (e.g. Hugging Face Space): same origin.
const API_BASE_URL =
  import.meta.env.VITE_API_URL || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');

/**
 * Checks the operational and model loading status of the backend.
 * @returns {Promise<{status: string, service: string, models_loaded: boolean, message?: string}>}
 */
export async function checkBackendHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: {
        'Accept': 'application/json',
      },
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      return {
        status: 'degraded',
        service: 'FUNDUS AI',
        models_loaded: false,
        message: errorData.detail || `Server returned HTTP ${response.status}`,
      };
    }

    const data = await response.json();
    return data;
  } catch (error) {
    return {
      status: 'offline',
      service: 'FUNDUS AI',
      models_loaded: false,
      message: 'Could not connect to the backend server. Please ensure FastAPI is running.',
    };
  }
}

/**
 * Sends a retinal fundus image to the backend for 5-class DR inference and Grad-CAM generation.
 * @param {File} file - Retinal fundus image (JPG, JPEG, PNG)
 * @returns {Promise<Object>} - Predicted class, grade, confidence, probabilities, and Grad-CAM overlay
 */
export async function predictFundusImage(file) {
  const formData = new FormData();
  formData.append('file', file);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      body: formData,
    });
  } catch (error) {
    throw new Error(
      'Network error: Unable to communicate with the FUNDUS AI backend. Please verify your connection and ensure the server is running.'
    );
  }

  if (!response.ok) {
    let errorMessage = `Server error (HTTP ${response.status})`;
    try {
      const errorJson = await response.json();
      if (errorJson && errorJson.detail) {
        errorMessage = errorJson.detail;
      }
    } catch {
      // Fallback to text status
    }
    throw new Error(errorMessage);
  }

  return await response.json();
}
