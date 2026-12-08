// ======================================
// REMBRANE - MRI UPLOAD & AI PREDICTION
// ======================================

// HTML ELEMENTS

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


// STATUS MESSAGE

const statusMessage = document.createElement('p');

statusMessage.id = 'analysis-status';
statusMessage.style.marginTop = '20px';
statusMessage.style.textAlign = 'center';

uploadArea.insertAdjacentElement('afterend', statusMessage);


// CLASS LABELS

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

    const allowedTypes = ['image/jpeg', 'image/png'];

    if (!allowedTypes.includes(file.type)) {

        alert('Please upload a JPG, JPEG or PNG image.');

        return;

    }

    if (file.size > 10 * 1024 * 1024) {

        alert('Image size must be less than 10 MB.');

        return;

    }


    // Display image preview

    const reader = new FileReader();

    reader.onload = function (e) {

        previewImage.src = e.target.result;

    };

    reader.readAsDataURL(file);


    fileName.textContent = file.name;

    imagePreview.style.display = 'flex';

    resultsContent.style.display = 'none';

    probabilityList.innerHTML = '';

    statusMessage.textContent = 'Preparing MRI scan...';


    // Automatically start AI prediction

    predictMRI(file);

}


// ======================================
// SEND IMAGE TO FLASK AI BACKEND
// ======================================

async function predictMRI(file) {

    statusMessage.textContent = 'AI is analysing your MRI scan...';

    resultsContent.style.display = 'none';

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

            throw new Error(data.error || 'Analysis failed.');

        }


        // GET PREDICTION

        const predictedClass = data.predicted_class;

        const predictedConfidence =
            data.probabilities[predictedClass];


        prediction.textContent =
            classNames[predictedClass] || predictedClass;

        confidence.textContent =
            'Model confidence: ' + predictedConfidence + '%';


       
// DISPLAY ONLY HIGHEST PROBABILITY

probabilityList.innerHTML = '';

        // SHOW RESULTS

resultsContent.style.display = 'block';

statusMessage.textContent =
    'Analysis completed successfully.';

// Automatically scroll to results
setTimeout(function () {

    resultsContent.scrollIntoView({
        behavior: 'smooth',
        block: 'center'
    });

}, 200);
    } catch (error) {

        console.error('MRI Analysis Error:', error);

        statusMessage.textContent =
            'Unable to analyse the MRI. Please check the backend connection and try again.';

    }

}



// ======================================
// REMOVE UPLOADED IMAGE
// ======================================

removeButton.addEventListener('click', function () {

    fileInput.value = '';

    previewImage.src = '';

    fileName.textContent = '';

    imagePreview.style.display = 'none';

    resultsContent.style.display = 'none';

    probabilityList.innerHTML = '';

    statusMessage.textContent = '';

});