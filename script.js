// ======================================
// REMBRANE - MRI ANALYSIS + GRAD-CAM
// ======================================


// ======================================
// HTML ELEMENTS
// ======================================

const fileInput = document.getElementById('mri-file');
const uploadArea = document.getElementById('upload-area');
const imagePreview = document.getElementById('image-preview');
const previewImage = document.getElementById('preview-image');
const fileName = document.getElementById('file-name');
const removeButton = document.getElementById('remove-image');

const resultsContent = document.getElementById('results-content');
const prediction = document.getElementById('prediction');
const confidence = document.getElementById('confidence');
const probabilityList = document.getElementById('probability-list');


// ======================================
// STATUS MESSAGE
// ======================================

const statusMessage = document.createElement('p');

statusMessage.id = 'analysis-status';
statusMessage.style.marginTop = '20px';
statusMessage.style.textAlign = 'center';

uploadArea.insertAdjacentElement('afterend', statusMessage);


// ======================================
// GRAD-CAM DISPLAY SECTION
// ======================================

const heatmapSection = document.createElement('section');

heatmapSection.id = 'heatmap-section';
heatmapSection.className = 'heatmap-section';
heatmapSection.style.display = 'none';

heatmapSection.innerHTML = `

    <div class="heatmap-heading">

        <p class="section-label">VISUAL EXPLANATION</p>

        <h2>AI Attention Map</h2>

        <p>
            Visual representation of the image regions
            that influenced the model's prediction.
        </p>

    </div>

    <div class="heatmap-grid">

        <div class="heatmap-card">

            <h3>Grad-CAM Visualization</h3>

            <img
                id="gradcam-image"
                alt="Grad-CAM heatmap overlay"
            >

        </div>

    </div>

    <p class="heatmap-disclaimer">

        Highlighted regions represent model activation,
        not confirmed tumor boundaries or clinical localization.

    </p>

`;

resultsContent.insertAdjacentElement(
    'afterend',
    heatmapSection
);

const gradcamImage = document.getElementById('gradcam-image');


// ======================================
// CLASS LABELS
// ======================================

const classNames = {

    glioma: 'Glioma',
    meningioma: 'Meningioma',
    no_tumor: 'No Tumor',
    pituitary: 'Pituitary'

};


// ======================================
// IMAGE SELECTION
// ======================================

fileInput.addEventListener('change', function () {

    const file = this.files[0];

    if (file) {
        handleImage(file);
    }

});


// ======================================
// DRAG AND DROP
// ======================================

uploadArea.addEventListener('dragover', function (e) {

    e.preventDefault();

    uploadArea.classList.add('dragging');

});


uploadArea.addEventListener('dragleave', function () {

    uploadArea.classList.remove('dragging');

});


uploadArea.addEventListener('drop', function (e) {

    e.preventDefault();

    uploadArea.classList.remove('dragging');

    const file = e.dataTransfer.files[0];

    if (file) {
        handleImage(file);
    }

});


// ======================================
// HANDLE UPLOADED IMAGE
// ======================================

function handleImage(file) {

    const allowedTypes = [
        'image/jpeg',
        'image/png'
    ];

    if (!allowedTypes.includes(file.type)) {

        alert('Please upload a JPG, JPEG or PNG image.');

        return;

    }

    if (file.size > 10 * 1024 * 1024) {

        alert('Image size must be less than 10 MB.');

        return;

    }


    // Display original MRI preview

    const reader = new FileReader();

    reader.onload = function (e) {

        previewImage.src = e.target.result;

    };

    reader.readAsDataURL(file);


    fileName.textContent = file.name;

    imagePreview.style.display = 'flex';

    resultsContent.style.display = 'none';

    heatmapSection.style.display = 'none';

    gradcamImage.src = '';

    probabilityList.innerHTML = '';

    statusMessage.textContent = 'Preparing MRI scan...';


    // Automatically start prediction

    predictMRI(file);

}


// ======================================
// SEND IMAGE TO FLASK BACKEND
// ======================================

async function predictMRI(file) {

    statusMessage.textContent =
        'AI is analysing your MRI scan...';

    resultsContent.style.display = 'none';

    heatmapSection.style.display = 'none';


    const formData = new FormData();

    formData.append('file', file);


    try {

        const response = await fetch(
            'http://127.0.0.1:5000/predict',
            {
                method: 'POST',
                body: formData
            }
        );


        const data = await response.json();


        if (!response.ok) {

            throw new Error(
                data.error || 'Analysis failed.'
            );

        }


        // ==================================
        // GET AI PREDICTION
        // ==================================

        const predictedClass = data.predicted_class;

        if (!predictedClass) {

            throw new Error('Prediction was not returned.');

        }


        const predictedConfidence =
            data.confidence ??
            data.probabilities?.[predictedClass];


        if (predictedConfidence === undefined) {

            throw new Error('Confidence value was not returned.');

        }


        // Display predicted category

        prediction.textContent =
            classNames[predictedClass] || predictedClass;


        // Display confidence

        confidence.textContent =
            'Model confidence: ' +
            Number(predictedConfidence).toFixed(2) +
            '%';


        // ==================================
        // SHOW CLASSIFICATION RESULTS
        // ==================================

        probabilityList.innerHTML = '';

        resultsContent.style.display = 'block';


        // ==================================
        // DISPLAY GRAD-CAM HEATMAP
        // ==================================

        if (data.heatmap) {

            gradcamImage.src = data.heatmap;

            heatmapSection.style.display = 'block';

            statusMessage.textContent =
                'Analysis and visual explanation completed successfully.';

        } else {

            heatmapSection.style.display = 'none';

            statusMessage.textContent =
                'Prediction completed. Heatmap was not returned by the backend.';

            console.warn(
                'Prediction succeeded, but no heatmap was returned.'
            );

        }


        // ==================================
        // AUTOMATIC SCROLL
        // ==================================

        setTimeout(function () {

            resultsContent.scrollIntoView({

                behavior: 'smooth',

                block: 'center'

            });

        }, 200);


    } catch (error) {

        console.error('MRI Analysis Error:', error);

        statusMessage.textContent =
            'Unable to complete MRI analysis. Please check the backend connection.';

        resultsContent.style.display = 'none';

        heatmapSection.style.display = 'none';

    }

}


// ======================================
// REMOVE UPLOADED IMAGE
// ======================================

removeButton.addEventListener('click', function () {

    fileInput.value = '';

    previewImage.src = '';

    gradcamImage.src = '';

    fileName.textContent = '';

    imagePreview.style.display = 'none';

    resultsContent.style.display = 'none';

    heatmapSection.style.display = 'none';

    probabilityList.innerHTML = '';

    statusMessage.textContent = '';

});
