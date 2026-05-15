document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewImage = document.getElementById('preview-image');
    const dropContent = document.querySelector('.drop-content');
    
    const predictBtn = document.getElementById('predict-btn');
    const clearBtn = document.getElementById('clear-btn');
    const btnText = predictBtn.querySelector('span');
    const loader = predictBtn.querySelector('.loader');
    
    const resultsSection = document.getElementById('results-section');
    const preprocessingSection = document.getElementById('preprocessing-section');
    
    let currentFile = null;

    // Drag and Drop Events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', handleDrop, false);
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    function handleFiles(files) {
        if (files.length > 0) {
            currentFile = files[0];
            showPreview(currentFile);
            predictBtn.disabled = false;
            clearBtn.disabled = false;
            
            // Hide previous results
            resultsSection.classList.add('hidden');
            preprocessingSection.classList.add('hidden');
        }
    }

    function showPreview(file) {
        const reader = new FileReader();
        reader.readAsDataURL(file);
        reader.onloadend = function() {
            previewImage.src = reader.result;
            previewImage.classList.remove('hidden');
            dropContent.classList.add('hidden');
        }
    }

    // Clear Button
    clearBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        previewImage.src = '';
        previewImage.classList.add('hidden');
        dropContent.classList.remove('hidden');
        predictBtn.disabled = true;
        clearBtn.disabled = true;
        
        resultsSection.classList.add('hidden');
        preprocessingSection.classList.add('hidden');
    });

    // Predict Button
    predictBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI Loading state
        predictBtn.disabled = true;
        clearBtn.disabled = true;
        btnText.classList.add('hidden');
        loader.classList.remove('hidden');
        
        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (data.error) {
                alert(`Error: ${data.error}`);
            } else {
                displayResults(data);
            }
        } catch (error) {
            alert('An error occurred while connecting to the server.');
            console.error(error);
        } finally {
            // Restore UI
            predictBtn.disabled = false;
            clearBtn.disabled = false;
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
        }
    });

    function displayResults(data) {
        // 1. Prediction Badge
        const badge = document.getElementById('prediction-badge');
        badge.textContent = data.prediction;
        badge.className = 'badge'; // reset
        if (data.prediction_code === 1) {
            badge.classList.add('high');
        } else {
            badge.classList.add('low');
        }

        // 2. Feature Bars
        const featureBarsContainer = document.getElementById('feature-bars');
        featureBarsContainer.innerHTML = '';
        
        const colorClass = data.prediction_code === 1 ? 'var(--danger)' : 'var(--success)';

        data.features.forEach((feat, index) => {
            const item = document.createElement('div');
            item.className = 'feature-item';
            
            item.innerHTML = `
                <div class="feature-header">
                    <span>${feat.name}</span>
                    <span class="feature-val">${feat.value.toFixed(4)}</span>
                </div>
                <div class="bar-bg">
                    <div class="bar-fill" style="background-color: ${colorClass};" id="bar-${index}"></div>
                </div>
            `;
            featureBarsContainer.appendChild(item);
            
            // Animate width after short delay to allow DOM to render
            setTimeout(() => {
                document.getElementById(`bar-${index}`).style.width = `${feat.norm * 100}%`;
            }, 50);
        });

        // 3. Preprocessing Steps
        const gallery = document.getElementById('steps-gallery');
        gallery.innerHTML = '';
        
        const orderedSteps = ["Original", "Grayscale", "Gaussian Blur", "CLAHE", "Canny Edges", "FFT Magnitude"];
        
        orderedSteps.forEach(stepName => {
            if (data.steps[stepName]) {
                const card = document.createElement('div');
                card.className = 'step-card';
                card.innerHTML = `
                    <div class="step-img-wrapper">
                        <img src="data:image/jpeg;base64,${data.steps[stepName]}" class="step-img" alt="${stepName}">
                    </div>
                    <div class="step-title">${stepName}</div>
                `;
                gallery.appendChild(card);
            }
        });

        // Show sections with animation
        resultsSection.classList.remove('hidden');
        preprocessingSection.classList.remove('hidden');
        resultsSection.classList.add('fade-in');
        preprocessingSection.classList.add('fade-in');
        
        // Scroll slightly down so results are visible
        window.scrollBy({ top: 300, behavior: 'smooth' });
    }
});
