/**
 * Clarity AI Studio - Frontend Application Logic
 * Supports Real-ESRGAN and GFPGAN AI Image Enhancement
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const dropPrompt = document.getElementById('dropPrompt');
    const uploadPreviewWrapper = document.getElementById('uploadPreviewWrapper');
    const uploadThumb = document.getElementById('uploadThumb');
    const previewFileName = document.getElementById('previewFileName');
    const previewFileDims = document.getElementById('previewFileDims');
    const btnRemoveFile = document.getElementById('btnRemoveFile');

    // Batch Enhance Elements
    const enhanceFileCountBadge = document.getElementById('enhanceFileCountBadge');
    const enhanceFilesListWrapper = document.getElementById('enhanceFilesListWrapper');
    const enhanceSelectedCount = document.getElementById('enhanceSelectedCount');
    const btnClearEnhanceFiles = document.getElementById('btnClearEnhanceFiles');
    const enhanceFilesGrid = document.getElementById('enhanceFilesGrid');
    const btnAddMoreEnhanceFiles = document.getElementById('btnAddMoreEnhanceFiles');

    // Batch Enhance Result Elements
    const batchEnhanceProcessingState = document.getElementById('batchEnhanceProcessingState');
    const batchEnhanceProgressBar = document.getElementById('batchEnhanceProgressBar');
    const batchEnhanceProgressPercent = document.getElementById('batchEnhanceProgressPercent');
    const batchEnhanceResultContainer = document.getElementById('batchEnhanceResultContainer');
    const batchEnhanceZipTitle = document.getElementById('batchEnhanceZipTitle');
    const batchEnhanceResultCount = document.getElementById('batchEnhanceResultCount');
    const batchEnhanceResultModel = document.getElementById('batchEnhanceResultModel');
    const batchEnhanceResultTime = document.getElementById('batchEnhanceResultTime');
    const btnSaveBatchEnhanceZipToDownloads = document.getElementById('btnSaveBatchEnhanceZipToDownloads');
    const btnDownloadBatchEnhanceZip = document.getElementById('btnDownloadBatchEnhanceZip');
    const btnResetBatchEnhance = document.getElementById('btnResetBatchEnhance');
    const batchEnhanceResultCountText = document.getElementById('batchEnhanceResultCountText');
    const batchEnhanceResultsGrid = document.getElementById('batchEnhanceResultsGrid');

    const sampleBtns = document.querySelectorAll('.btn-sample');
    const modelCards = document.querySelectorAll('.model-card');
    const scaleBtns = document.querySelectorAll('.btn-scale');
    const faceEnhanceToggle = document.getElementById('faceEnhanceToggle');
    const btnEnhance = document.getElementById('btnEnhance');
    const btnEnhanceText = document.getElementById('btnEnhanceText');

    // Workspace States
    const emptyState = document.getElementById('emptyState');
    const processingState = document.getElementById('processingState');
    const resultContainer = document.getElementById('resultContainer');
    const processingStatusText = document.getElementById('processingStatusText');
    const processingSubText = document.getElementById('processingSubText');

    // Comparison Elements
    const comparisonStage = document.getElementById('comparisonStage');
    const sliderWrapper = document.getElementById('sliderWrapper');
    const sliderBox = document.getElementById('sliderBox');
    const sideWrapper = document.getElementById('sideWrapper');
    const imgEnhanced = document.getElementById('imgEnhanced');
    const imgOriginal = document.getElementById('imgOriginal');
    const sliderClip = document.getElementById('sliderClip');
    const sliderHandle = document.getElementById('sliderHandle');
    const sideImgOrig = document.getElementById('sideImgOrig');
    const sideImgEnh = document.getElementById('sideImgEnh');

    // View tabs & Zoom
    const viewTabs = document.querySelectorAll('.view-tab');
    const btnZoomFit = document.getElementById('btnZoomFit');
    const btnZoomToggle = document.getElementById('btnZoomToggle');
    const btnReset = document.getElementById('btnReset');
    const btnDownload = document.getElementById('btnDownload');
    const btnDownloadJpg = document.getElementById('btnDownloadJpg');
    const btnSaveToDownloads = document.getElementById('btnSaveToDownloads');

    // Stats Bar
    const statResolution = document.getElementById('statResolution');
    const statPixels = document.getElementById('statPixels');
    const statFilesize = document.getElementById('statFilesize');
    const statDuration = document.getElementById('statDuration');

    // History
    const historySection = document.getElementById('historySection');
    const historyList = document.getElementById('historyList');

    // State Variables
    let currentFile = null;
    let currentSampleId = null;
    let selectedEnhanceFiles = [];
    let selectedScale = 4;
    let isProcessing = false;
    let currentResultData = null;
    let isZoomed = false;

    // Slider Dragging State
    let isDraggingSlider = false;
    let sliderPos = 50; // percentage

    // Fetch System Info on Load
    fetchSystemInfo();
    fetchHistory();

    // 1. File Upload & Drag-and-Drop
    dropZone.addEventListener('click', (e) => {
        if (e.target !== btnRemoveFile && !btnRemoveFile.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleEnhanceFilesSelect(e.target.files);
        }
    });

    if (btnAddMoreEnhanceFiles) {
        btnAddMoreEnhanceFiles.addEventListener('click', (e) => {
            e.stopPropagation();
            fileInput.click();
        });
    }

    if (btnClearEnhanceFiles) {
        btnClearEnhanceFiles.addEventListener('click', (e) => {
            e.stopPropagation();
            selectedEnhanceFiles = [];
            resetFileInput();
        });
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        if (dt.files && dt.files.length > 0) {
            handleEnhanceFilesSelect(dt.files);
        }
    });

    // Clipboard Paste (Ctrl+V)
    window.addEventListener('paste', (e) => {
        const items = e.clipboardData?.items;
        if (!items) return;
        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                const blob = items[i].getAsFile();
                handleEnhanceFilesSelect([blob], 'Ảnh từ Clipboard.png');
                showToast('Đã dán ảnh từ Clipboard thành công!');
                break;
            }
        }
    });

    btnRemoveFile.addEventListener('click', (e) => {
        e.stopPropagation();
        resetFileInput();
    });

    function handleEnhanceFilesSelect(files, customName = null) {
        const fileArr = Array.from(files).filter(f => f.type.startsWith('image/'));
        if (fileArr.length === 0) {
            showToast('Vui lòng chọn tệp hình ảnh hợp lệ (PNG, JPG, WEBP, BMP)', 'error');
            return;
        }

        currentSampleId = null;

        // Auto recommend Anime model if PNG or cartoon-like name
        const hasAnimeHint = fileArr.some(f => f.name.toLowerCase().endsWith('.png') || f.name.toLowerCase().includes('anime') || f.name.toLowerCase().includes('art'));
        if (hasAnimeHint) {
            const animeRadio = document.getElementById('modelAnime');
            if (animeRadio) {
                animeRadio.checked = true;
                updateActiveModelCard();
                showToast('💡 Đã tự động chọn mô hình Anime Cel Art (Tối ưu sắc nét viền vẽ 2D / sticker)!');
            }
        }

        // If currently in single mode and adding more
        if (fileArr.length === 1 && selectedEnhanceFiles.length === 0) {
            currentFile = fileArr[0];
            selectedEnhanceFiles = [currentFile];

            const reader = new FileReader();
            reader.onload = (e) => {
                const dataUrl = e.target.result;
                const img = new Image();
                img.onload = () => {
                    uploadThumb.src = dataUrl;
                    previewFileName.textContent = customName || currentFile.name;
                    const sizeKb = (currentFile.size / 1024).toFixed(1);
                    previewFileDims.textContent = `${img.naturalWidth} x ${img.naturalHeight} px · ${sizeKb} KB`;

                    dropPrompt.classList.add('hidden');
                    uploadPreviewWrapper.classList.remove('hidden');
                    if (enhanceFilesListWrapper) enhanceFilesListWrapper.classList.add('hidden');
                    if (enhanceFileCountBadge) enhanceFileCountBadge.classList.add('hidden');
                    btnEnhance.disabled = false;
                    btnEnhanceText.textContent = 'Bắt Đầu Làm Nét Chi Tiết';
                };
                img.src = dataUrl;
            };
            reader.readAsDataURL(currentFile);
        } else {
            // Multi-image batch mode
            fileArr.forEach(f => {
                // Avoid duplicates by name + size
                if (!selectedEnhanceFiles.some(existing => existing.name === f.name && existing.size === f.size)) {
                    selectedEnhanceFiles.push(f);
                }
            });

            currentFile = null;
            dropPrompt.classList.add('hidden');
            uploadPreviewWrapper.classList.add('hidden');
            if (enhanceFilesListWrapper) enhanceFilesListWrapper.classList.remove('hidden');
            if (enhanceFileCountBadge) {
                enhanceFileCountBadge.classList.remove('hidden');
                enhanceFileCountBadge.textContent = `${selectedEnhanceFiles.length} ảnh`;
            }
            if (enhanceSelectedCount) enhanceSelectedCount.textContent = selectedEnhanceFiles.length;

            renderEnhanceFilesGrid();
            btnEnhance.disabled = false;
            btnEnhanceText.textContent = `⚡ Bắt Đầu Làm Nét Hàng Loạt (${selectedEnhanceFiles.length} ảnh)`;
        }
    }

    function renderEnhanceFilesGrid() {
        if (!enhanceFilesGrid) return;
        enhanceFilesGrid.innerHTML = '';
        selectedEnhanceFiles.forEach((file, idx) => {
            const card = document.createElement('div');
            card.className = 'batch-file-card';
            card.style.cssText = 'display: flex; align-items: center; gap: 8px; background: rgba(255,255,255,0.05); padding: 6px 10px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);';
            
            const thumbUrl = URL.createObjectURL(file);
            const sizeKb = (file.size / 1024).toFixed(1);

            card.innerHTML = `
                <img src="${thumbUrl}" style="width: 36px; height: 36px; border-radius: 6px; object-fit: cover;">
                <div style="flex: 1; overflow: hidden; min-width: 0;">
                    <div style="font-size: 12px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${file.name}</div>
                    <div style="font-size: 11px; color: var(--text-muted);">${sizeKb} KB</div>
                </div>
                <button type="button" class="btn-remove-mini" data-idx="${idx}" style="background: transparent; border: none; color: #ef4444; cursor: pointer; padding: 4px;" title="Xóa">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            `;

            card.querySelector('.btn-remove-mini').addEventListener('click', (e) => {
                e.stopPropagation();
                selectedEnhanceFiles.splice(idx, 1);
                if (selectedEnhanceFiles.length === 0) {
                    resetFileInput();
                } else if (selectedEnhanceFiles.length === 1) {
                    handleEnhanceFilesSelect([selectedEnhanceFiles[0]]);
                } else {
                    if (enhanceSelectedCount) enhanceSelectedCount.textContent = selectedEnhanceFiles.length;
                    if (enhanceFileCountBadge) enhanceFileCountBadge.textContent = `${selectedEnhanceFiles.length} ảnh`;
                    btnEnhanceText.textContent = `⚡ Bắt Đầu Làm Nét Hàng Loạt (${selectedEnhanceFiles.length} ảnh)`;
                    renderEnhanceFilesGrid();
                }
            });

            enhanceFilesGrid.appendChild(card);
        });
    }

    function resetFileInput() {
        currentFile = null;
        currentSampleId = null;
        selectedEnhanceFiles = [];
        fileInput.value = '';
        dropPrompt.classList.remove('hidden');
        uploadPreviewWrapper.classList.add('hidden');
        if (enhanceFilesListWrapper) enhanceFilesListWrapper.classList.add('hidden');
        if (enhanceFileCountBadge) enhanceFileCountBadge.classList.add('hidden');
        btnEnhance.disabled = true;
        btnEnhanceText.textContent = 'Bắt Đầu Làm Nét Chi Tiết';
    }

    // 2. Sample Presets
    sampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const sampleType = btn.dataset.sample;
            loadSample(sampleType);
        });
    });

    function loadSample(sampleType) {
        currentSampleId = sampleType;
        currentFile = null;

        if (sampleType === 'portrait') {
            uploadThumb.src = '/static/samples/sample_portrait_lowres.jpg';
            previewFileName.textContent = 'sample_portrait_lowres.jpg (Chân dung cũ)';
            previewFileDims.textContent = '280 x 280 px · Ảnh mẫu nén';
            
            // Auto configure best model
            document.getElementById('modelCombo').checked = true;
            updateActiveModelCard();
            selectedScale = 4;
            updateScaleButtons();
            faceEnhanceToggle.checked = true;

        } else if (sampleType === 'anime') {
            uploadThumb.src = '/static/samples/sample_anime_lowres.jpg';
            previewFileName.textContent = 'sample_anime_lowres.jpg (Cyberpunk Anime)';
            previewFileDims.textContent = '280 x 280 px · Ảnh mẫu nén';
            
            // Auto configure best model
            document.getElementById('modelAnime').checked = true;
            updateActiveModelCard();
            selectedScale = 4;
            updateScaleButtons();
            faceEnhanceToggle.checked = false;
        }

        dropPrompt.classList.add('hidden');
        uploadPreviewWrapper.classList.remove('hidden');
        btnEnhance.disabled = false;
        showToast(`Đã nạp ảnh mẫu: ${sampleType === 'portrait' ? 'Chân dung cổ điển' : 'Anime'}!`);
    }

    // 3. Model & Parameter Configuration
    modelCards.forEach(card => {
        card.addEventListener('click', () => {
            setTimeout(updateActiveModelCard, 50);
        });
    });

    function updateActiveModelCard() {
        modelCards.forEach(card => {
            const input = card.querySelector('input');
            if (input.checked) {
                card.classList.add('active');
                if (input.value === 'scunet') {
                    selectedScale = 1;
                    updateScaleButtons();
                }
            } else {
                card.classList.remove('active');
            }
        });
    }

    scaleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            selectedScale = parseInt(btn.dataset.scale);
            updateScaleButtons();
        });
    });

    function updateScaleButtons() {
        scaleBtns.forEach(b => {
            if (parseInt(b.dataset.scale) === selectedScale) {
                b.classList.add('active');
            } else {
                b.classList.remove('active');
            }
        });
    }

    // 4. Enhance Action
    btnEnhance.addEventListener('click', () => {
        if (isProcessing) return;
        if (selectedEnhanceFiles && selectedEnhanceFiles.length > 1) {
            runBatchEnhance();
        } else {
            runEnhance();
        }
    });

    async function runEnhance() {
        if (!currentFile && !currentSampleId) {
            showToast('Vui lòng chọn hoặc tải lên một hình ảnh trước!', 'error');
            return;
        }

        isProcessing = true;
        btnEnhance.disabled = true;
        btnEnhanceText.textContent = 'Đang xử lý trên GPU...';

        // Update UI states
        emptyState.classList.add('hidden');
        resultContainer.classList.add('hidden');
        if (batchEnhanceResultContainer) batchEnhanceResultContainer.classList.add('hidden');
        processingState.classList.remove('hidden');

        // Dynamic step animation
        animateProcessingSteps();

        const selectedModel = document.querySelector('input[name="modelType"]:checked')?.value || 'combo';
        const isFaceEnhance = faceEnhanceToggle.checked;

        const formData = new FormData();
        formData.append('model_type', selectedModel);
        formData.append('outscale', selectedScale);
        formData.append('face_enhance', isFaceEnhance ? 'true' : 'false');

        if (currentSampleId) {
            formData.append('sample_id', currentSampleId);
        } else if (currentFile) {
            formData.append('image', currentFile);
        }

        try {
            const response = await fetch('/api/enhance', {
                method: 'POST',
                body: formData
            });

            const res = await response.json();

            if (res.status === 'success') {
                displayResult(res.data);
                showToast(`Làm nét hoàn tất trong ${res.data.stats.duration_sec}s!`);
                fetchHistory();
            } else {
                throw new Error(res.message || 'Lỗi xử lý ảnh.');
            }
        } catch (err) {
            console.error('Enhance error:', err);
            showToast(`Lỗi: ${err.message}`, 'error');
            processingState.classList.add('hidden');
            emptyState.classList.remove('hidden');
        } finally {
            isProcessing = false;
            btnEnhance.disabled = false;
            btnEnhanceText.textContent = 'Bắt Đầu Làm Nét Chi Tiết';
        }
    }

    // Batch Enhance Flow (Nhiều ảnh cùng lúc)
    async function runBatchEnhance() {
        if (!selectedEnhanceFiles || selectedEnhanceFiles.length === 0) return;

        isProcessing = true;
        btnEnhance.disabled = true;
        btnEnhanceText.textContent = `Đang xử lý ${selectedEnhanceFiles.length} ảnh trên GPU...`;

        emptyState.classList.add('hidden');
        resultContainer.classList.add('hidden');
        if (batchEnhanceResultContainer) batchEnhanceResultContainer.classList.add('hidden');
        if (batchEnhanceProcessingState) batchEnhanceProcessingState.classList.remove('hidden');

        const selectedModel = document.querySelector('input[name="modelType"]:checked')?.value || 'anime';
        const isFaceEnhance = faceEnhanceToggle.checked;

        const formData = new FormData();
        formData.append('model_type', selectedModel);
        formData.append('outscale', selectedScale);
        formData.append('face_enhance', isFaceEnhance ? 'true' : 'false');

        selectedEnhanceFiles.forEach(f => {
            formData.append('images', f);
        });

        // Dynamic progress bar
        let progress = 10;
        if (batchEnhanceProgressBar) batchEnhanceProgressBar.style.width = '10%';
        if (batchEnhanceProgressPercent) batchEnhanceProgressPercent.textContent = `Đang tải ${selectedEnhanceFiles.length} ảnh vào VRAM (10%)...`;

        const progressTimer = setInterval(() => {
            if (!isProcessing) {
                clearInterval(progressTimer);
                return;
            }
            if (progress < 90) {
                progress += Math.floor(Math.random() * 8) + 4;
                if (progress > 90) progress = 90;
                if (batchEnhanceProgressBar) batchEnhanceProgressBar.style.width = `${progress}%`;
                const currentItem = Math.min(selectedEnhanceFiles.length, Math.ceil((progress / 100) * selectedEnhanceFiles.length));
                if (batchEnhanceProgressPercent) {
                    batchEnhanceProgressPercent.textContent = `Đang xử lý ảnh ${currentItem}/${selectedEnhanceFiles.length} trên RTX 3060 (${progress}%)...`;
                }
            }
        }, 600);

        try {
            const response = await fetch('/api/batch-enhance', {
                method: 'POST',
                body: formData
            });

            const res = await response.json();
            clearInterval(progressTimer);

            if (res.status === 'success') {
                if (batchEnhanceProgressBar) batchEnhanceProgressBar.style.width = '100%';
                if (batchEnhanceProgressPercent) batchEnhanceProgressPercent.textContent = 'Hoàn tất 100%!';
                displayBatchEnhanceResult(res.data);
                showToast(`Đã làm nét xong ${res.data.total_files} ảnh trong ${res.data.total_duration_sec}s!`);
                fetchHistory();
            } else {
                throw new Error(res.message || 'Lỗi khi làm nét hàng loạt.');
            }
        } catch (err) {
            console.error('Batch enhance error:', err);
            showToast(`Lỗi: ${err.message}`, 'error');
            if (batchEnhanceProcessingState) batchEnhanceProcessingState.classList.add('hidden');
            emptyState.classList.remove('hidden');
        } finally {
            isProcessing = false;
            btnEnhance.disabled = false;
            btnEnhanceText.textContent = `⚡ Bắt Đầu Làm Nét Hàng Loạt (${selectedEnhanceFiles.length} ảnh)`;
        }
    }

    function displayBatchEnhanceResult(data) {
        if (batchEnhanceProcessingState) batchEnhanceProcessingState.classList.add('hidden');
        if (batchEnhanceResultContainer) batchEnhanceResultContainer.classList.remove('hidden');

        if (batchEnhanceZipTitle) batchEnhanceZipTitle.textContent = data.zip_filename;
        if (batchEnhanceResultCount) batchEnhanceResultCount.textContent = data.total_files;
        if (batchEnhanceResultCountText) batchEnhanceResultCountText.textContent = data.total_files;
        if (batchEnhanceResultModel) batchEnhanceResultModel.textContent = data.model_used === 'anime' ? 'ANIME (CEL ART)' : data.model_used.toUpperCase();
        if (batchEnhanceResultTime) batchEnhanceResultTime.textContent = `${data.total_duration_sec}s (tb: ${data.avg_duration_sec}s/ảnh)`;

        if (btnDownloadBatchEnhanceZip) {
            btnDownloadBatchEnhanceZip.onclick = () => {
                window.location.href = data.zip_url;
            };
        }

        if (btnSaveBatchEnhanceZipToDownloads) {
            btnSaveBatchEnhanceZipToDownloads.onclick = () => {
                saveBatchEnhanceZipToDownloads(data.zip_filename);
            };
        }

        if (btnResetBatchEnhance) {
            btnResetBatchEnhance.onclick = () => {
                selectedEnhanceFiles = [];
                resetFileInput();
                if (batchEnhanceResultContainer) batchEnhanceResultContainer.classList.add('hidden');
                emptyState.classList.remove('hidden');
            };
        }

        // Render Gallery Grid
        if (batchEnhanceResultsGrid) {
            batchEnhanceResultsGrid.innerHTML = '';
            data.images.forEach(item => {
                const card = document.createElement('div');
                card.className = 'batch-result-card glass-card';
                card.style.cssText = 'padding: 12px; border-radius: 12px; background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08); display: flex; flex-direction: column; gap: 10px;';
                
                card.innerHTML = `
                    <div style="position: relative; border-radius: 8px; overflow: hidden; height: 180px; background: #0b0f19; display: flex; align-items: center; justify-content: center;">
                        <img src="${item.enhanced_url}" alt="${item.enhanced_filename}" style="max-width: 100%; max-height: 100%; object-fit: contain;">
                        <button type="button" class="btn-preview-split" style="position: absolute; bottom: 8px; right: 8px; background: rgba(0,0,0,0.75); color: #00f0ff; border: 1px solid rgba(0,240,255,0.4); border-radius: 6px; padding: 4px 8px; font-size: 11px; cursor: pointer; display: flex; align-items: center; gap: 4px;" title="Xem thanh trượt so sánh ảnh này">
                            <i class="fa-solid fa-arrows-left-right"></i> So sánh
                        </button>
                    </div>
                    <div style="font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="${item.original_filename}">
                        ${item.original_filename}
                    </div>
                    <div style="font-size: 11px; color: var(--text-muted); display: flex; justify-content: space-between;">
                        <span>${item.stats.orig_width}x${item.stats.orig_height} ➔ <strong style="color: #00f0ff;">${item.stats.final_width}x${item.stats.final_height}</strong></span>
                        <span>${item.orig_size_kb} KB ➔ <strong style="color: #10b981;">${item.enhanced_size_kb} KB</strong></span>
                    </div>
                    <div style="display: flex; gap: 8px; margin-top: 4px;">
                        <a href="${item.download_url}" class="btn-secondary-sm" style="flex: 1; text-align: center; text-decoration: none; padding: 6px 8px; font-size: 12px; border-radius: 6px; background: rgba(255,255,255,0.06); color: white; display: inline-flex; align-items: center; justify-content: center; gap: 4px;">
                            <i class="fa-solid fa-download"></i> Tải PNG
                        </a>
                        <button type="button" class="btn-save-item-downloads" style="flex: 1; padding: 6px 8px; font-size: 12px; border-radius: 6px; background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 4px;" title="Lưu thẳng vào Downloads">
                            <i class="fa-solid fa-folder-arrow-down"></i> Downloads
                        </button>
                    </div>
                `;

                // Wire individual download save
                card.querySelector('.btn-save-item-downloads').onclick = () => {
                    saveBatchEnhanceItemToDownloads(item.batch_id, item.enhanced_filename);
                };

                // Wire "So sánh" button to open comparison slider for this image!
                card.querySelector('.btn-preview-split').onclick = () => {
                    if (batchEnhanceResultContainer) batchEnhanceResultContainer.classList.add('hidden');
                    displayResult({
                        enhanced_url: item.enhanced_url,
                        original_url: item.original_url,
                        download_url: item.download_url,
                        download_jpg_url: item.download_url,
                        filename: item.enhanced_filename,
                        original_filename: item.original_filename,
                        stats: item.stats,
                        file_sizes: {
                            original_kb: item.orig_size_kb,
                            enhanced_kb: item.enhanced_size_kb,
                            enhanced_mb: (item.enhanced_size_kb / 1024).toFixed(2)
                        }
                    });
                    showToast(`Đang xem so sánh Trước/Sau: ${item.original_filename}`);
                };

                batchEnhanceResultsGrid.appendChild(card);
            });
        }
    }

    async function saveBatchEnhanceZipToDownloads(filename) {
        try {
            const formData = new FormData();
            formData.append('filename', filename);
            const res = await fetch('/api/save-batch-zip-to-downloads', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            if (data.status === 'success') {
                showToast(`Đã lưu file ZIP vào Downloads: ${filename}`);
            } else {
                throw new Error(data.message);
            }
        } catch (e) {
            showToast(`Lỗi: ${e.message}`, 'error');
        }
    }

    async function saveBatchEnhanceItemToDownloads(batchId, filename) {
        try {
            const formData = new FormData();
            formData.append('batch_id', batchId);
            formData.append('filename', filename);
            const res = await fetch('/api/save-batch-enhance-item-to-downloads', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            if (data.status === 'success') {
                showToast(`Đã lưu ${filename} vào Downloads!`);
            } else {
                throw new Error(data.message);
            }
        } catch (e) {
            showToast(`Lỗi: ${e.message}`, 'error');
        }
    }

    function animateProcessingSteps() {
        const steps = [
            { text: 'Đang tải ảnh vào VRAM...', sub: 'Khởi tạo bộ đệm ma trận Tensor trên NVIDIA RTX 3060...' },
            { text: 'Chạy mạng nơ-ron Real-ESRGAN...', sub: 'Đang tái cấu trúc các chi tiết bị vỡ và khử nhiễu ảnh...' },
            { text: 'Phục hồi chi tiết & khuôn mặt GFPGAN...', sub: 'Tái tạo đường nét sắc sảo chân thực...' },
            { text: 'Xuất kết quả độ phân giải cao...', sub: 'Hoàn tất ghép mảng pixel và lưu ảnh 4K...' }
        ];

        let i = 0;
        const interval = setInterval(() => {
            if (!isProcessing) {
                clearInterval(interval);
                return;
            }
            if (i < steps.length) {
                processingStatusText.textContent = steps[i].text;
                processingSubText.textContent = steps[i].sub;
                i++;
            }
        }, 1200);
    }

    // 5. Display Result & Slider Setup
    function displayResult(data) {
        currentResultData = data;
        processingState.classList.add('hidden');
        resultContainer.classList.remove('hidden');

        // Set Image Sources
        imgEnhanced.src = data.enhanced_url;
        imgOriginal.src = data.original_url;
        sideImgOrig.src = data.original_url;
        sideImgEnh.src = data.enhanced_url;

        // Update Stats Bar
        const s = data.stats;
        statResolution.textContent = `${s.orig_width}x${s.orig_height} ➔ ${s.final_width}x${s.final_height}`;
        statPixels.textContent = `${s.orig_mp} MP ➔ ${s.final_mp} MP (+${(s.final_mp / Math.max(s.orig_mp, 0.01)).toFixed(0)}x)`;
        statFilesize.textContent = `${data.file_sizes.original_kb} KB ➔ ${data.file_sizes.enhanced_mb} MB`;
        statDuration.textContent = `⚡ ${s.duration_sec} giây`;

        // Reset Slider to 50%
        setSliderPosition(50);
        setViewMode('slider');

        // Ensure clip image sync after load
        imgEnhanced.onload = syncSliderImages;
        window.addEventListener('resize', syncSliderImages);
    }

    function syncSliderImages() {
        if (!imgEnhanced.complete) return;
        const renderedW = imgEnhanced.offsetWidth;
        const renderedH = imgEnhanced.offsetHeight;

        // Sync original image dimensions inside clip
        imgOriginal.style.width = `${renderedW}px`;
        imgOriginal.style.height = `${renderedH}px`;
    }

    // Slider Dragging Logic
    function setSliderPosition(percentage) {
        sliderPos = Math.max(0, Math.min(100, percentage));
        if (sliderBox) {
            sliderBox.style.setProperty('--slider-pos', `${sliderPos}%`);
        }
        sliderClip.style.clipPath = `inset(0 ${100 - sliderPos}% 0 0)`;
        sliderHandle.style.left = `${sliderPos}%`;
    }

    function onSliderMove(e) {
        if (!isDraggingSlider) return;
        const rect = (sliderBox || sliderWrapper).getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        if (clientX === undefined) return;
        const offsetX = clientX - rect.left;
        const percentage = (offsetX / rect.width) * 100;
        setSliderPosition(percentage);
    }

    sliderHandle.addEventListener('mousedown', (e) => {
        isDraggingSlider = true;
        sliderHandle.classList.add('dragging');
        e.preventDefault();
    });

    sliderWrapper.addEventListener('mousedown', (e) => {
        isDraggingSlider = true;
        sliderHandle.classList.add('dragging');
        onSliderMove(e);
    });

    window.addEventListener('mousemove', onSliderMove);
    window.addEventListener('mouseup', () => {
        if (isDraggingSlider) {
            isDraggingSlider = false;
            sliderHandle.classList.remove('dragging');
        }
    });

    // Touch Support
    sliderHandle.addEventListener('touchstart', (e) => {
        isDraggingSlider = true;
        sliderHandle.classList.add('dragging');
    });

    window.addEventListener('touchmove', onSliderMove);
    window.addEventListener('touchend', () => {
        if (isDraggingSlider) {
            isDraggingSlider = false;
            sliderHandle.classList.remove('dragging');
        }
    });

    // 6. View Mode Switcher
    viewTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const mode = tab.dataset.mode;
            setViewMode(mode);
        });
    });

    function setViewMode(mode) {
        viewTabs.forEach(t => t.classList.toggle('active', t.dataset.mode === mode));

        if (mode === 'slider') {
            sliderWrapper.classList.remove('hidden');
            sideWrapper.classList.add('hidden');
            sliderClip.classList.remove('hidden');
            sliderHandle.classList.remove('hidden');
            setSliderPosition(50);
            setTimeout(syncSliderImages, 50);
        } else if (mode === 'side') {
            sliderWrapper.classList.add('hidden');
            sideWrapper.classList.remove('hidden');
        } else if (mode === 'enhanced') {
            sliderWrapper.classList.remove('hidden');
            sideWrapper.classList.add('hidden');
            sliderClip.classList.remove('hidden');
            sliderHandle.classList.add('hidden');
            setSliderPosition(0);
        } else if (mode === 'original') {
            sliderWrapper.classList.remove('hidden');
            sideWrapper.classList.add('hidden');
            sliderClip.classList.remove('hidden');
            sliderHandle.classList.add('hidden');
            setSliderPosition(100);
        }
    }

    // 7. Zoom & Reset Controls
    btnZoomToggle.addEventListener('click', () => {
        isZoomed = !isZoomed;
        if (isZoomed) {
            imgEnhanced.style.transform = 'scale(1.8)';
            imgOriginal.style.transform = 'scale(1.8)';
            imgEnhanced.style.transition = 'transform 0.3s ease';
            imgOriginal.style.transition = 'transform 0.3s ease';
            btnZoomToggle.innerHTML = '<i class="fa-solid fa-magnifying-glass-minus"></i>';
            showToast('Đã phóng to chi tiết 180%!');
        } else {
            resetZoom();
        }
    });

    btnZoomFit.addEventListener('click', resetZoom);

    function resetZoom() {
        isZoomed = false;
        imgEnhanced.style.transform = 'none';
        imgOriginal.style.transform = 'none';
        btnZoomToggle.innerHTML = '<i class="fa-solid fa-magnifying-glass-plus"></i>';
    }

    btnReset.addEventListener('click', () => {
        resultContainer.classList.add('hidden');
        emptyState.classList.remove('hidden');
        resetFileInput();
    });

    // 7.1 Save directly to Windows Downloads folder
    if (btnSaveToDownloads) {
        btnSaveToDownloads.addEventListener('click', async () => {
            if (!currentResultData) return;
            const filename = currentResultData.filename;
            showToast('Đang lưu tệp vào thư mục Downloads...');
            try {
                const formData = new FormData();
                formData.append('filename', filename);
                const res = await fetch('/api/save-to-downloads', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp vào Downloads: ${data.filename}`);
                } else {
                    throw new Error(data.message || 'Lỗi khi lưu tệp');
                }
            } catch (err) {
                console.error('Save to downloads error:', err);
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    // Download handlers (Ensures proper .png / .jpg extension)
    btnDownload.addEventListener('click', () => {
        if (!currentResultData) return;
        const filename = `ClarityAI_enhanced_${currentResultData.id}.png`;
        const url = currentResultData.download_url || `/api/download/${currentResultData.filename}`;
        triggerDownload(url, filename);
    });

    if (btnDownloadJpg) {
        btnDownloadJpg.addEventListener('click', () => {
            if (!currentResultData) return;
            const filename = `ClarityAI_enhanced_${currentResultData.id}.jpg`;
            const jpgUrl = currentResultData.download_jpg_url || `/api/download-jpg/${currentResultData.filename}`;
            triggerDownload(jpgUrl, filename);
        });
    }

    async function triggerDownload(url, filename) {
        showToast(`Đang tải ảnh: ${filename}...`);
        try {
            const res = await fetch(url);
            if (!res.ok) throw new Error('Không thể tải tệp từ máy chủ');
            const blob = await res.blob();
            const blobUrl = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.style.display = 'none';
            a.href = blobUrl;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            setTimeout(() => {
                window.URL.revokeObjectURL(blobUrl);
                document.body.removeChild(a);
            }, 1000);
            showToast(`Đã tải xuống thành công: ${filename}!`);
        } catch (e) {
            console.warn('Blob download failed, using standard link', e);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
        }
    }

    // 8. System Info
    async function fetchSystemInfo() {
        try {
            const res = await fetch('/api/system-info');
            const data = await res.json();
            if (data.status === 'success') {
                const info = data.info;
                const gpuText = `${info.gpu_name} · ${info.vram_total_gb}GB CUDA`;
                document.getElementById('gpuStatusText').textContent = gpuText;
            }
        } catch (e) {
            console.warn('System info check failed', e);
        }
    }

    // 9. History Gallery
    async function fetchHistory() {
        try {
            const res = await fetch('/api/history');
            const data = await res.json();
            if (data.status === 'success' && data.history.length > 0) {
                renderHistory(data.history);
            }
        } catch (e) {
            console.warn('History check failed', e);
        }
    }

    function renderHistory(list) {
        historySection.classList.remove('hidden');
        historyList.innerHTML = '';
        list.forEach(item => {
            const div = document.createElement('div');
            div.className = 'history-item';
            div.title = `${item.original_filename} (${item.timestamp})`;
            const thumbSrc = item.enhanced_url || item.result_url || item.original_url;
            div.innerHTML = `<img src="${thumbSrc}" alt="Thumbnail">`;
            div.addEventListener('click', () => {
                if (item.result_url && tabBtnAspect) {
                    tabBtnAspect.click();
                    displayAspectResult(item);
                } else {
                    tabBtnEnhancer.click();
                    displayResult(item);
                }
            });
            historyList.appendChild(div);
        });
    }

    // Toast Helper
    let toastTimeout;
    function showToast(message, type = 'info') {
        const toast = document.getElementById('toast');
        const toastMsg = document.getElementById('toastMsg');
        const toastIcon = document.getElementById('toastIcon');

        toastMsg.textContent = message;
        if (type === 'error') {
            toast.style.borderColor = '#ef4444';
            toastIcon.className = 'fa-solid fa-circle-exclamation';
            toastIcon.style.color = '#ef4444';
        } else {
            toast.style.borderColor = 'var(--primary)';
            toastIcon.className = 'fa-solid fa-circle-check';
            toastIcon.style.color = '#34d399';
        }

        toast.classList.remove('hidden');
        clearTimeout(toastTimeout);
        toastTimeout = setTimeout(() => {
            toast.classList.add('hidden');
        }, 3500);
    }
    window.showToast = showToast;

    // ==========================================
    // 10. TOP NAV TAB SWITCHER (Enhance vs Aspect vs Batch vs Compress vs Generator vs Chatbot vs BgRemover vs Converter)
    // ==========================================
    const tabBtnEnhancer = document.getElementById('tabBtnEnhancer');
    const tabBtnAspect = document.getElementById('tabBtnAspect');
    const tabBtnBatchResize = document.getElementById('tabBtnBatchResize');
    const tabBtnGenerator = document.getElementById('tabBtnGenerator');
    const tabBtnChatbot = document.getElementById('tabBtnChatbot');
    const tabBtnCompressor = document.getElementById('tabBtnCompressor');
    const tabBtnBgRemover = document.getElementById('tabBtnBgRemover');
    const tabBtnConverter = document.getElementById('tabBtnConverter');
    const tabBtnCoordinates = document.getElementById('tabBtnCoordinates');
    const tabBtnSvgStudio = document.getElementById('tabBtnSvgStudio');
    const tabBtnWarehouse = document.getElementById('tabBtnWarehouse');

    const viewEnhancer = document.getElementById('viewEnhancer');
    const viewAspect = document.getElementById('viewAspect');
    const viewBatchResize = document.getElementById('viewBatchResize');
    const viewGenerator = document.getElementById('viewGenerator');
    const viewChatbot = document.getElementById('viewChatbot');
    const viewCompressor = document.getElementById('viewCompressor');
    const viewBgRemover = document.getElementById('viewBgRemover');
    const viewConverter = document.getElementById('viewConverter');
    const viewCoordinates = document.getElementById('viewCoordinates');
    const viewSvgStudio = document.getElementById('viewSvgStudio');
    const viewWarehouse = document.getElementById('viewWarehouse');

    function switchAppTab(activeTab) {
        // Tab buttons
        tabBtnEnhancer.classList.toggle('active', activeTab === 'enhancer');
        tabBtnAspect.classList.toggle('active', activeTab === 'aspect');
        if (tabBtnBatchResize) tabBtnBatchResize.classList.toggle('active', activeTab === 'batch');
        if (tabBtnGenerator) tabBtnGenerator.classList.toggle('active', activeTab === 'generator');
        if (tabBtnChatbot) tabBtnChatbot.classList.toggle('active', activeTab === 'chatbot');
        if (tabBtnCompressor) tabBtnCompressor.classList.toggle('active', activeTab === 'compress');
        if (tabBtnBgRemover) tabBtnBgRemover.classList.toggle('active', activeTab === 'bgremover');
        if (tabBtnConverter) tabBtnConverter.classList.toggle('active', activeTab === 'converter');
        if (tabBtnCoordinates) tabBtnCoordinates.classList.toggle('active', activeTab === 'coordinates');
        if (tabBtnSvgStudio) tabBtnSvgStudio.classList.toggle('active', activeTab === 'svg');
        if (tabBtnWarehouse) tabBtnWarehouse.classList.toggle('active', activeTab === 'warehouse');

        // Views
        viewEnhancer.classList.toggle('hidden', activeTab !== 'enhancer');
        viewAspect.classList.toggle('hidden', activeTab !== 'aspect');
        if (viewBatchResize) viewBatchResize.classList.toggle('hidden', activeTab !== 'batch');
        if (viewGenerator) viewGenerator.classList.toggle('hidden', activeTab !== 'generator');
        if (viewChatbot) viewChatbot.classList.toggle('hidden', activeTab !== 'chatbot');
        if (viewCompressor) viewCompressor.classList.toggle('hidden', activeTab !== 'compress');
        if (viewBgRemover) viewBgRemover.classList.toggle('hidden', activeTab !== 'bgremover');
        if (viewConverter) viewConverter.classList.toggle('hidden', activeTab !== 'converter');
        if (viewCoordinates) {
            viewCoordinates.classList.toggle('hidden', activeTab !== 'coordinates');
            if (activeTab === 'coordinates' && window.coordInspectorRefit) {
                setTimeout(window.coordInspectorRefit, 60);
            }
                if (viewSvgStudio) {
            viewSvgStudio.classList.toggle('hidden', activeTab !== 'svg');
        }
        if (viewWarehouse) {
            viewWarehouse.classList.toggle('hidden', activeTab !== 'warehouse');
            if (activeTab === 'warehouse' && window.refreshDataWarehouse) {
                window.refreshDataWarehouse();
            }
        }
}

        // Auto scroll to chat bottom if opening chatbot
        if (activeTab === 'chatbot') {
            const chatBox = document.getElementById('chatMessagesContainer');
            if (chatBox) setTimeout(() => { chatBox.scrollTop = chatBox.scrollHeight; }, 100);
        }
    }

    if (tabBtnEnhancer) {
        tabBtnEnhancer.addEventListener('click', () => switchAppTab('enhancer'));
    }
    if (tabBtnAspect) {
        tabBtnAspect.addEventListener('click', () => switchAppTab('aspect'));
    }
    if (tabBtnBatchResize) {
        tabBtnBatchResize.addEventListener('click', () => switchAppTab('batch'));
    }
    if (tabBtnGenerator) {
        tabBtnGenerator.addEventListener('click', () => switchAppTab('generator'));
    }
    if (tabBtnChatbot) {
        tabBtnChatbot.addEventListener('click', () => switchAppTab('chatbot'));
    }
    if (tabBtnCompressor) {
        tabBtnCompressor.addEventListener('click', () => switchAppTab('compress'));
    }
    if (tabBtnBgRemover) {
        tabBtnBgRemover.addEventListener('click', () => switchAppTab('bgremover'));
    }
    if (tabBtnConverter) {
        tabBtnConverter.addEventListener('click', () => switchAppTab('converter'));
    }
    if (tabBtnCoordinates) {
        tabBtnCoordinates.addEventListener('click', () => switchAppTab('coordinates'));
    }
    if (tabBtnSvgStudio) {
        tabBtnSvgStudio.addEventListener('click', () => switchAppTab('svg'));
    }
    if (tabBtnWarehouse) {
        tabBtnWarehouse.addEventListener('click', () => switchAppTab('warehouse'));
    }

    // ==========================================
    // 11. ASPECT RATIO STUDIO CLIENT LOGIC
    // ==========================================
    const aspectDropZone = document.getElementById('aspectDropZone');
    const aspectFileInput = document.getElementById('aspectFileInput');
    const aspectDropPrompt = document.getElementById('aspectDropPrompt');
    const aspectPreviewWrapper = document.getElementById('aspectPreviewWrapper');
    const aspectThumb = document.getElementById('aspectThumb');
    const aspectFileName = document.getElementById('aspectFileName');
    const aspectFileDims = document.getElementById('aspectFileDims');
    const btnRemoveAspectFile = document.getElementById('btnRemoveAspectFile');

    const btnReuseEnhanced = document.getElementById('btnReuseEnhanced');
    const aspectSampleBtns = document.querySelectorAll('.aspect-sample-btn');
    const ratioCards = document.querySelectorAll('.ratio-card');
    const methodCards = document.querySelectorAll('.method-card');
    const padColorOptions = document.getElementById('padColorOptions');
    const colorBtns = document.querySelectorAll('.btn-color');

    const btnConvertAspect = document.getElementById('btnConvertAspect');
    const btnConvertAspectText = document.getElementById('btnConvertAspectText');
    const aspectEmptyState = document.getElementById('aspectEmptyState');
    const aspectProcessingState = document.getElementById('aspectProcessingState');
    const aspectResultContainer = document.getElementById('aspectResultContainer');

    const aspectResultImg = document.getElementById('aspectResultImg');
    const aspectRatioTag = document.getElementById('aspectRatioTag');
    const aspectRatioDimsText = document.getElementById('aspectRatioDimsText');
    const aspectStatRatio = document.getElementById('aspectStatRatio');
    const aspectStatResolution = document.getElementById('aspectStatResolution');
    const aspectStatMode = document.getElementById('aspectStatMode');

    const btnResetAspect = document.getElementById('btnResetAspect');
    const btnSaveAspectToDownloads = document.getElementById('btnSaveAspectToDownloads');
    const btnDownloadAspectPng = document.getElementById('btnDownloadAspectPng');
    const btnDownloadAspectJpg = document.getElementById('btnDownloadAspectJpg');

    let currentAspectFile = null;
    let currentAspectSourceFilename = null;
    let currentAspectSampleId = null;
    let selectedBgColor = 'black';
    let currentAspectResult = null;

    if (aspectDropZone) {
        aspectDropZone.addEventListener('click', (e) => {
            if (e.target !== btnRemoveAspectFile && !btnRemoveAspectFile.contains(e.target)) {
                aspectFileInput.click();
            }
        });

        aspectFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleAspectFile(e.target.files[0]);
            }
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            aspectDropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                aspectDropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(eventName => {
            aspectDropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                aspectDropZone.classList.remove('dragover');
            });
        });

        aspectDropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt.files && dt.files[0]) {
                handleAspectFile(dt.files[0]);
            }
        });

        btnRemoveAspectFile.addEventListener('click', (e) => {
            e.stopPropagation();
            resetAspectInput();
        });
    }

    function handleAspectFile(file) {
        currentAspectFile = file;
        currentAspectSourceFilename = null;
        currentAspectSampleId = null;

        const reader = new FileReader();
        reader.onload = (e) => {
            const dataUrl = e.target.result;
            const img = new Image();
            img.onload = () => {
                aspectThumb.src = dataUrl;
                aspectFileName.textContent = file.name;
                const ratioStr = (img.naturalWidth / img.naturalHeight).toFixed(2);
                aspectFileDims.textContent = `${img.naturalWidth} x ${img.naturalHeight} (Tỷ lệ: ${ratioStr}:1)`;
                aspectDropPrompt.classList.add('hidden');
                aspectPreviewWrapper.classList.remove('hidden');
                btnConvertAspect.disabled = false;
            };
            img.src = dataUrl;
        };
        reader.readAsDataURL(file);
    }

    function resetAspectInput() {
        currentAspectFile = null;
        currentAspectSourceFilename = null;
        currentAspectSampleId = null;
        aspectFileInput.value = '';
        aspectDropPrompt.classList.remove('hidden');
        aspectPreviewWrapper.classList.add('hidden');
        btnConvertAspect.disabled = true;
    }

    // Reuse enhanced image from Tab 1
    if (btnReuseEnhanced) {
        btnReuseEnhanced.addEventListener('click', () => {
            if (currentResultData && currentResultData.enhanced_url) {
                currentAspectFile = null;
                currentAspectSampleId = null;
                currentAspectSourceFilename = currentResultData.filename;

                aspectThumb.src = currentResultData.enhanced_url;
                aspectFileName.textContent = `[Ảnh Đã Làm Nét] ${currentResultData.filename}`;
                const s = currentResultData.stats;
                aspectFileDims.textContent = `${s.final_width} x ${s.final_height} (${(s.final_width/s.final_height).toFixed(2)}:1)`;
                aspectDropPrompt.classList.add('hidden');
                aspectPreviewWrapper.classList.remove('hidden');
                btnConvertAspect.disabled = false;
                showToast('Đã nạp ảnh từ tab Làm Nét thành công!');
            } else {
                showToast('Bạn chưa có ảnh nào vừa làm nét ở Tab 1. Hãy tải ảnh mới lên nhé!', 'error');
            }
        });
    }

    // Sample buttons for aspect
    aspectSampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const sampleType = btn.dataset.sample;
            currentAspectSampleId = sampleType;
            currentAspectFile = null;
            currentAspectSourceFilename = null;

            if (sampleType === 'anime') {
                aspectThumb.src = '/static/samples/sample_anime_lowres.jpg';
                aspectFileName.textContent = 'sample_anime_lowres.jpg (Ngang)';
                aspectFileDims.textContent = 'Ảnh mẫu Anime';
            } else {
                aspectThumb.src = '/static/samples/sample_portrait_lowres.jpg';
                aspectFileName.textContent = 'sample_portrait_lowres.jpg (Vuông)';
                aspectFileDims.textContent = 'Ảnh mẫu Chân Dung';
            }
            aspectDropPrompt.classList.add('hidden');
            aspectPreviewWrapper.classList.remove('hidden');
            btnConvertAspect.disabled = false;
        });
    });

    const cropAlignOptions = document.getElementById('cropAlignOptions');
    const alignBtns = document.querySelectorAll('.btn-align');
    let selectedAlign = 'center';

    alignBtns.forEach(b => {
        b.addEventListener('click', () => {
            alignBtns.forEach(btn => btn.classList.remove('active'));
            b.classList.add('active');
            selectedAlign = b.dataset.align;
        });
    });

    // Ratio Radio Cards
    ratioCards.forEach(card => {
        card.addEventListener('click', () => {
            ratioCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
        });
    });

    // Method Radio Cards
    methodCards.forEach(card => {
        card.addEventListener('click', () => {
            methodCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
            const mode = card.querySelector('input').value;
            if (mode === 'pad_color') {
                padColorOptions?.classList.remove('hidden');
            } else {
                padColorOptions?.classList.add('hidden');
            }
            if (mode === 'smart_crop') {
                cropAlignOptions?.classList.remove('hidden');
            } else {
                cropAlignOptions?.classList.add('hidden');
            }
        });
    });

    // Color buttons
    colorBtns.forEach(b => {
        b.addEventListener('click', () => {
            colorBtns.forEach(btn => btn.classList.remove('active'));
            b.classList.add('active');
            selectedBgColor = b.dataset.color;
        });
    });

    // Run Aspect Conversion
    if (btnConvertAspect) {
        btnConvertAspect.addEventListener('click', async () => {
            if (!currentAspectFile && !currentAspectSourceFilename && !currentAspectSampleId) return;

            btnConvertAspect.disabled = true;
            btnConvertAspectText.textContent = 'Đang chuyển đổi...';
            aspectEmptyState.classList.add('hidden');
            aspectResultContainer.classList.add('hidden');
            aspectProcessingState.classList.remove('hidden');

            const targetRatio = document.querySelector('input[name="targetRatio"]:checked')?.value || '1:1';
            const mode = document.querySelector('input[name="aspectMode"]:checked')?.value || 'ai_expand';

            const formData = new FormData();
            formData.append('target_ratio', targetRatio);
            formData.append('mode', mode);
            formData.append('align', selectedAlign);
            formData.append('bg_color', selectedBgColor);
            formData.append('resolution_mode', 'standard');
            formData.append('bg_color', selectedBgColor);
            formData.append('resolution_mode', 'standard');

            if (currentAspectFile) {
                formData.append('image', currentAspectFile);
            } else if (currentAspectSourceFilename) {
                formData.append('source_filename', currentAspectSourceFilename);
            } else if (currentAspectSampleId) {
                formData.append('sample_id', currentAspectSampleId);
            }

            try {
                const res = await fetch('/api/convert-aspect', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    currentAspectResult = data.data;
                    displayAspectResult(data.data);
                    showToast(`Đã đổi tỷ lệ thành công trong ${data.data.stats.duration_sec}s!`);
                    fetchHistory();
                } else {
                    throw new Error(data.message || 'Lỗi xử lý ảnh.');
                }
            } catch (err) {
                console.error('Aspect conversion error:', err);
                showToast(`Lỗi: ${err.message}`, 'error');
                aspectProcessingState.classList.add('hidden');
                aspectEmptyState.classList.remove('hidden');
            } finally {
                btnConvertAspect.disabled = false;
                btnConvertAspectText.textContent = 'Chuyển Đổi Tỷ Lệ Ngay';
            }
        });
    }

    function displayAspectResult(data) {
        aspectProcessingState.classList.add('hidden');
        aspectResultContainer.classList.remove('hidden');

        aspectResultImg.src = data.result_url;
        const s = data.stats;
        aspectRatioTag.textContent = s.ratio_name;
        aspectRatioDimsText.textContent = `${s.orig_width}x${s.orig_height} ➔ ${s.final_width}x${s.final_height}`;

        aspectStatRatio.textContent = s.target_ratio;
        aspectStatResolution.textContent = `${s.final_width} x ${s.final_height}`;
        const modeLabels = {
            'ai_expand': '✨ AI Sinh Không Gian Mới (Outpaint AI - Giữ trọn 100% ảnh)',
            'smart_crop': 'Cắt tràn khung hình (Zoom & Crop)',
            'stretch': 'Co giãn tràn khung (Stretch)',
            'blur_expand': 'Mở rộng nền mờ (Ambient Blur)',
            'pad_color': 'Khung viền màu (Fit & Pad)'
        };
        aspectStatMode.textContent = modeLabels[s.mode] || s.mode;
        aspectResultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    if (btnResetAspect) {
        btnResetAspect.addEventListener('click', () => {
            aspectResultContainer.classList.add('hidden');
            aspectEmptyState.classList.remove('hidden');
            resetAspectInput();
        });
    }

    // Aspect Download Actions
    if (btnSaveAspectToDownloads) {
        btnSaveAspectToDownloads.addEventListener('click', async () => {
            if (!currentAspectResult) return;
            const filename = currentAspectResult.filename;
            showToast('Đang lưu tệp vào thư mục Downloads...');
            try {
                const formData = new FormData();
                formData.append('filename', filename);
                const res = await fetch('/api/save-to-downloads', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp vào Downloads: ${data.filename}`);
                } else {
                    throw new Error(data.message);
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    if (btnDownloadAspectPng) {
        btnDownloadAspectPng.addEventListener('click', () => {
            if (!currentAspectResult) return;
            const filename = `ClarityAI_${currentAspectResult.filename}`;
            triggerDownload(currentAspectResult.download_url, filename);
        });
    }

    if (btnDownloadAspectJpg) {
        btnDownloadAspectJpg.addEventListener('click', () => {
            if (!currentAspectResult) return;
            const filename = `ClarityAI_${currentAspectResult.filename.replace('.png', '.jpg')}`;
            triggerDownload(currentAspectResult.download_jpg_url, filename);
        });
    }

    // ==========================================
    // 12. BATCH RESIZE STUDIO CLIENT LOGIC (NEW FEATURE)
    // ==========================================
    const batchDropZone = document.getElementById('batchDropZone');
    const batchFileInput = document.getElementById('batchFileInput');
    const batchDropPrompt = document.getElementById('batchDropPrompt');
    const batchFilesListWrapper = document.getElementById('batchFilesListWrapper');
    const batchSelectedCount = document.getElementById('batchSelectedCount');
    const btnClearBatchFiles = document.getElementById('btnClearBatchFiles');
    const batchFilesGrid = document.getElementById('batchFilesGrid');
    const btnAddMoreFiles = document.getElementById('btnAddMoreFiles');
    const batchFileCountBadge = document.getElementById('batchFileCountBadge');

    const batchTargetWidth = document.getElementById('batchTargetWidth');
    const batchTargetHeight = document.getElementById('batchTargetHeight');
    const btnSwapDims = document.getElementById('btnSwapDims');
    const presetTags = document.querySelectorAll('.preset-tag');
    const resizeModeCards = document.querySelectorAll('.resize-mode-card');

    const btnRunBatchResize = document.getElementById('btnRunBatchResize');
    const btnRunBatchResizeText = document.getElementById('btnRunBatchResizeText');

    const batchEmptyState = document.getElementById('batchEmptyState');
    const batchProcessingState = document.getElementById('batchProcessingState');
    const batchResultContainer = document.getElementById('batchResultContainer');
    const batchProcessTitle = document.getElementById('batchProcessTitle');
    const batchProcessSub = document.getElementById('batchProcessSub');
    const batchProgressBar = document.getElementById('batchProgressBar');
    const batchProgressPercent = document.getElementById('batchProgressPercent');

    const batchZipTitle = document.getElementById('batchZipTitle');
    const batchResultCount = document.getElementById('batchResultCount');
    const batchResultDims = document.getElementById('batchResultDims');
    const batchResultZipSize = document.getElementById('batchResultZipSize');
    const batchResultCountText = document.getElementById('batchResultCountText');
    const batchResultsGrid = document.getElementById('batchResultsGrid');

    const btnDownloadBatchZip = document.getElementById('btnDownloadBatchZip');
    const btnSaveBatchZipToDownloads = document.getElementById('btnSaveBatchZipToDownloads');
    const btnResetBatch = document.getElementById('btnResetBatch');

    // State Variables for Batch
    let selectedBatchFiles = [];
    let isBatchProcessing = false;
    let currentBatchResult = null;
    let batchPreviewUrls = [];

    // 1. File Upload & Trigger
    if (batchDropZone) {
        batchDropZone.addEventListener('click', (e) => {
            if (e.target !== btnClearBatchFiles && !btnClearBatchFiles.contains(e.target)) {
                batchFileInput.click();
            }
        });

        if (btnAddMoreFiles) {
            btnAddMoreFiles.addEventListener('click', (e) => {
                e.stopPropagation();
                batchFileInput.click();
            });
        }

        batchFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                appendBatchFiles(Array.from(e.target.files));
                batchFileInput.value = ''; // Reset input so same files can be re-selected if needed
            }
        });

        // Drag & Drop
        ['dragenter', 'dragover'].forEach(evt => {
            batchDropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                batchDropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(evt => {
            batchDropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                batchDropZone.classList.remove('dragover');
            });
        });

        batchDropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt && dt.files && dt.files.length > 0) {
                appendBatchFiles(Array.from(dt.files));
            }
        });
    }

    // Clipboard Paste for Batch when in batch view
    document.addEventListener('paste', (e) => {
        if (!viewBatchResize || viewBatchResize.classList.contains('hidden')) return;
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;

        const pastedFiles = [];
        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                const blob = items[i].getAsFile();
                if (blob) {
                    const ext = blob.type.split('/')[1] || 'png';
                    const fileName = `pasted_batch_${Date.now()}_${i + 1}.${ext}`;
                    const file = new File([blob], fileName, { type: blob.type });
                    pastedFiles.push(file);
                }
            }
        }
        if (pastedFiles.length > 0) {
            appendBatchFiles(pastedFiles);
            showToast(`📋 Đã dán ${pastedFiles.length} ảnh từ Clipboard!`);
        }
    });

    // Append files to batch list (avoiding exact duplicates)
    function appendBatchFiles(newFiles) {
        const validExtensions = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp', 'image/bmp'];
        let addedCount = 0;

        newFiles.forEach(file => {
            if (!validExtensions.includes(file.type) && !file.name.match(/\.(png|jpe?g|webp|bmp|jfif)$/i)) {
                return;
            }
            // Check duplicate by name and size
            const isDuplicate = selectedBatchFiles.some(f => f.name === file.name && f.size === file.size);
            if (!isDuplicate) {
                selectedBatchFiles.push(file);
                addedCount++;
            }
        });

        if (addedCount > 0) {
            renderBatchFilesList();
            showToast(`Đã thêm ${addedCount} ảnh vào danh sách resize.`);
        }
    }

    // Render file preview cards in Step 1
    function renderBatchFilesList() {
        // Clean up previous object URLs
        batchPreviewUrls.forEach(url => URL.revokeObjectURL(url));
        batchPreviewUrls = [];

        const count = selectedBatchFiles.length;

        if (count === 0) {
            batchFilesListWrapper.classList.add('hidden');
            batchDropPrompt.classList.remove('hidden');
            batchFileCountBadge.classList.add('hidden');
            btnRunBatchResize.disabled = true;
            btnRunBatchResizeText.textContent = 'Bắt Đầu Resize Hàng Loạt (0 ảnh)';
            return;
        }

        batchFilesListWrapper.classList.remove('hidden');
        batchDropPrompt.classList.add('hidden');
        batchFileCountBadge.classList.remove('hidden');
        batchFileCountBadge.textContent = `${count} ảnh`;
        batchSelectedCount.textContent = count;

        btnRunBatchResize.disabled = false;
        btnRunBatchResizeText.textContent = `Bắt Đầu Resize Hàng Loạt (${count} ảnh)`;

        // Render mini grid
        batchFilesGrid.innerHTML = '';
        selectedBatchFiles.forEach((file, index) => {
            const blobUrl = URL.createObjectURL(file);
            batchPreviewUrls.push(blobUrl);

            const card = document.createElement('div');
            card.className = 'batch-file-card';

            const sizeText = file.size > 1024 * 1024 
                ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
                : `${Math.round(file.size / 1024)} KB`;

            card.innerHTML = `
                <img src="${blobUrl}" alt="${file.name}" class="batch-file-thumb">
                <div class="batch-file-name" title="${file.name}">${file.name}</div>
                <div class="batch-file-meta">
                    <span>#${index + 1}</span>
                    <span>${sizeText}</span>
                </div>
                <button type="button" class="btn-remove-batch-item" title="Xóa ảnh này" data-index="${index}">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            `;

            // Remove single item listener
            const removeBtn = card.querySelector('.btn-remove-batch-item');
            removeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                selectedBatchFiles.splice(index, 1);
                renderBatchFilesList();
            });

            batchFilesGrid.appendChild(card);
        });
    }

    // Clear all batch files
    if (btnClearBatchFiles) {
        btnClearBatchFiles.addEventListener('click', (e) => {
            e.stopPropagation();
            selectedBatchFiles = [];
            renderBatchFilesList();
            showToast('Đã xóa tất cả ảnh đã chọn.');
        });
    }

    // Swap Width and Height
    if (btnSwapDims) {
        btnSwapDims.addEventListener('click', () => {
            const currentW = batchTargetWidth.value;
            const currentH = batchTargetHeight.value;
            batchTargetWidth.value = currentH;
            batchTargetHeight.value = currentW;
            syncPresetState();
            showToast(`Đã hoán đổi kích thước: ${batchTargetWidth.value} x ${batchTargetHeight.value} px`);
        });
    }

    // Preset Dimensions Buttons
    presetTags.forEach(btn => {
        btn.addEventListener('click', () => {
            presetTags.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const w = btn.getAttribute('data-w');
            const h = btn.getAttribute('data-h');
            batchTargetWidth.value = w;
            batchTargetHeight.value = h;
        });
    });

    [batchTargetWidth, batchTargetHeight].forEach(inp => {
        if (inp) {
            inp.addEventListener('input', () => {
                syncPresetState();
            });
        }
    });

    function syncPresetState() {
        const w = batchTargetWidth.value;
        const h = batchTargetHeight.value;
        presetTags.forEach(btn => {
            if (btn.getAttribute('data-w') === w && btn.getAttribute('data-h') === h) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });
    }

    // Resize Mode Radio Cards
    resizeModeCards.forEach(card => {
        card.addEventListener('click', () => {
            resizeModeCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
            const radio = card.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;
        });
    });

    // 2. Run Batch Resize
    if (btnRunBatchResize) {
        btnRunBatchResize.addEventListener('click', async () => {
            if (selectedBatchFiles.length === 0 || isBatchProcessing) return;

            const targetW = parseInt(batchTargetWidth.value, 10);
            const targetH = parseInt(batchTargetHeight.value, 10);

            if (isNaN(targetW) || isNaN(targetH) || targetW < 16 || targetH < 16 || targetW > 12000 || targetH > 12000) {
                showToast('Vui lòng nhập chiều rộng và chiều cao hợp lệ (từ 16 đến 12000 px).', 'error');
                return;
            }

            const selectedMode = document.querySelector('input[name="batchResizeMode"]:checked')?.value || 'stretch';

            // Switch to Processing State
            isBatchProcessing = true;
            btnRunBatchResize.disabled = true;
            batchEmptyState.classList.add('hidden');
            batchResultContainer.classList.add('hidden');
            batchProcessingState.classList.remove('hidden');

            batchProcessTitle.textContent = `Đang Resize ${selectedBatchFiles.length} Ảnh...`;
            batchProcessSub.textContent = `Hệ thống đang chuyển đổi tất cả ảnh sang chuẩn PNG ${targetW}x${targetH} (không viền đen) và nén ZIP...`;
            batchProgressBar.style.width = '15%';
            batchProgressPercent.textContent = 'Đang tải tệp lên server...';

            // Progress bar simulation
            let prog = 15;
            const progressInterval = setInterval(() => {
                if (prog < 88) {
                    prog += Math.floor(Math.random() * 8) + 4;
                    if (prog > 88) prog = 88;
                    batchProgressBar.style.width = `${prog}%`;
                    batchProgressPercent.textContent = `Đang xử lý ${prog}%...`;
                }
            }, 300);

            try {
                const formData = new FormData();
                formData.append('width', targetW);
                formData.append('height', targetH);
                formData.append('mode', selectedMode);

                selectedBatchFiles.forEach(file => {
                    formData.append('images', file);
                });

                const res = await fetch('/api/batch-resize', {
                    method: 'POST',
                    body: formData
                });

                clearInterval(progressInterval);
                const data = await res.json();

                if (data.status === 'success') {
                    batchProgressBar.style.width = '100%';
                    batchProgressPercent.textContent = 'Hoàn tất 100%!';

                    setTimeout(() => {
                        currentBatchResult = data;
                        displayBatchResults(data);
                        showToast(`✅ Đã resize thành công ${data.total_files} ảnh sang PNG! Nhấn Tải Về Trọn Bộ để nhận file ZIP.`);
                    }, 400);
                } else {
                    throw new Error(data.message || 'Xử lý thất bại');
                }
            } catch (err) {
                clearInterval(progressInterval);
                showToast(`Lỗi: ${err.message}`, 'error');
                batchProcessingState.classList.add('hidden');
                batchEmptyState.classList.remove('hidden');
            } finally {
                isBatchProcessing = false;
                btnRunBatchResize.disabled = false;
            }
        });
    }

    // Display Batch Results
    function displayBatchResults(data) {
        batchProcessingState.classList.add('hidden');
        batchResultContainer.classList.remove('hidden');

        // ZIP Card Info
        batchZipTitle.textContent = data.zip_filename;
        batchResultCount.textContent = data.total_files;
        batchResultDims.textContent = `${data.target_w} x ${data.target_h} px`;
        batchResultZipSize.textContent = `${data.zip_size_mb} MB`;
        batchResultCountText.textContent = data.total_files;

        // Render images grid
        batchResultsGrid.innerHTML = '';
        data.images.forEach((item, idx) => {
            const card = document.createElement('div');
            card.className = 'batch-result-card';
            card.innerHTML = `
                <div class="batch-result-img-box">
                    <img src="${item.url}?t=${Date.now()}" alt="${item.filename}" class="batch-result-img" loading="lazy">
                </div>
                <div class="batch-result-info">
                    <div class="batch-result-filename" title="${item.filename}">${item.filename}</div>
                    <div class="batch-result-dims">
                        <i class="fa-solid fa-check text-cyan"></i>
                        <span>${item.orig_w}x${item.orig_h} ➔ <strong>${item.target_w}x${item.target_h}</strong></span>
                    </div>
                    <div class="batch-result-bottom">
                        <span class="batch-result-filesize">${item.size_kb} KB · PNG</span>
                        <div class="batch-card-actions">
                            <button type="button" class="btn-download-single-png" title="Tải riêng tệp PNG qua trình duyệt">
                                <i class="fa-solid fa-download"></i> Tải PNG
                            </button>
                            <button type="button" class="btn-save-single-downloads" title="Lưu trực tiếp vào thư mục Downloads của Windows">
                                <i class="fa-solid fa-folder-arrow-down"></i> Lưu Downloads
                            </button>
                        </div>
                    </div>
                </div>
            `;

            // Single image download button
            const singleBtn = card.querySelector('.btn-download-single-png');
            singleBtn.addEventListener('click', () => {
                triggerDownload(item.download_url, item.filename);
            });

            // Single image save to downloads button
            const saveBtn = card.querySelector('.btn-save-single-downloads');
            saveBtn.addEventListener('click', async () => {
                showToast(`Đang lưu ảnh ${item.filename} vào Downloads...`);
                try {
                    const fd = new FormData();
                    fd.append('batch_id', item.batch_id || data.batch_id);
                    fd.append('filename', item.filename);
                    const res = await fetch('/api/save-batch-item-to-downloads', {
                        method: 'POST',
                        body: fd
                    });
                    const d = await res.json();
                    if (d.status === 'success') {
                        showToast(`✅ Đã lưu trực tiếp vào Downloads: ${d.filename}`);
                    } else {
                        throw new Error(d.message);
                    }
                } catch (e) {
                    showToast(`Lỗi: ${e.message}`, 'error');
                }
            });

            batchResultsGrid.appendChild(card);
        });

        // Scroll smoothly to results
        batchResultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // Download ZIP Action
    if (btnDownloadBatchZip) {
        btnDownloadBatchZip.addEventListener('click', () => {
            if (!currentBatchResult) return;
            triggerDownload(currentBatchResult.zip_url, currentBatchResult.zip_filename);
            showToast(`📦 Đang tải file ZIP: ${currentBatchResult.zip_filename}`);
        });
    }

    // Save ZIP Directly to Downloads Folder
    if (btnSaveBatchZipToDownloads) {
        btnSaveBatchZipToDownloads.addEventListener('click', async () => {
            if (!currentBatchResult) return;
            const filename = currentBatchResult.zip_filename;
            showToast('Đang lưu tệp ZIP vào thư mục Downloads của máy...');

            try {
                const formData = new FormData();
                formData.append('filename', filename);
                const res = await fetch('/api/save-batch-zip-to-downloads', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp file ZIP vào Downloads: ${data.filename}`);
                } else {
                    throw new Error(data.message);
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    // Reset Batch Studio
    if (btnResetBatch) {
        btnResetBatch.addEventListener('click', () => {
            batchResultContainer.classList.add('hidden');
            batchEmptyState.classList.remove('hidden');
            selectedBatchFiles = [];
            renderBatchFilesList();
        });
    }

    // ==========================================
    // 13. SMART TARGET-MB COMPRESSOR STUDIO LOGIC
    // ==========================================
    const compressDropZone = document.getElementById('compressDropZone');
    const compressFileInput = document.getElementById('compressFileInput');
    const compressDropPrompt = document.getElementById('compressDropPrompt');
    const compressPreviewWrapper = document.getElementById('compressPreviewWrapper');
    const compressThumb = document.getElementById('compressThumb');
    const compressFileName = document.getElementById('compressFileName');
    const compressFileDims = document.getElementById('compressFileDims');
    const btnRemoveCompressFile = document.getElementById('btnRemoveCompressFile');

    // Multi-file Preview Elements
    const compressFilesListWrapper = document.getElementById('compressFilesListWrapper');
    const compressSelectedCount = document.getElementById('compressSelectedCount');
    const btnClearCompressFiles = document.getElementById('btnClearCompressFiles');
    const compressFilesGrid = document.getElementById('compressFilesGrid');
    const btnAddMoreCompressFiles = document.getElementById('btnAddMoreCompressFiles');

    const btnReuseForCompress = document.getElementById('btnReuseForCompress');
    const compressSampleBtns = document.querySelectorAll('.compress-sample-btn');

    const targetMbInput = document.getElementById('targetMbInput');
    const presetTagsMb = document.querySelectorAll('.preset-tag-mb');
    const compressFmtCards = document.querySelectorAll('.compress-fmt-card');

    const btnRunCompress = document.getElementById('btnRunCompress');
    const btnRunCompressText = document.getElementById('btnRunCompressText');

    const compressEmptyState = document.getElementById('compressEmptyState');
    const compressProcessingState = document.getElementById('compressProcessingState');
    const compressResultContainer = document.getElementById('compressResultContainer');
    const compressProcessTitle = document.getElementById('compressProcessTitle');
    const compressProcessSub = document.getElementById('compressProcessSub');

    // Batch Result Elements for Compressor
    const compressBatchResultContainer = document.getElementById('compressBatchResultContainer');
    const compressZipTitle = document.getElementById('compressZipTitle');
    const compressBatchResultCount = document.getElementById('compressBatchResultCount');
    const compressBatchReduction = document.getElementById('compressBatchReduction');
    const compressBatchZipSize = document.getElementById('compressBatchZipSize');
    const compressBatchCountText = document.getElementById('compressBatchCountText');
    const btnDownloadCompressZip = document.getElementById('btnDownloadCompressZip');
    const btnSaveCompressZipToDownloads = document.getElementById('btnSaveCompressZipToDownloads');
    const btnResetCompressBatch = document.getElementById('btnResetCompressBatch');
    const compressResultsGrid = document.getElementById('compressResultsGrid');

    // Result & Slider Elements (for Single View)
    const compressComparisonStage = document.getElementById('compressComparisonStage');
    const compressSliderWrapper = document.getElementById('compressSliderWrapper');
    const compressSliderBox = document.getElementById('compressSliderBox');
    const compressSliderClip = document.getElementById('compressSliderClip');
    const compressSliderHandle = document.getElementById('compressSliderHandle');
    const compressImgResult = document.getElementById('compressImgResult');
    const compressImgOriginal = document.getElementById('compressImgOriginal');
    const compressTagBefore = document.getElementById('compressTagBefore');
    const compressTagAfter = document.getElementById('compressTagAfter');
    const chkKeepOriginalResolution = document.getElementById('chkKeepOriginalResolution');

    // Stats Bar Elements
    const compressStatOrigSize = document.getElementById('compressStatOrigSize');
    const compressStatNewSize = document.getElementById('compressStatNewSize');
    const compressStatReduction = document.getElementById('compressStatReduction');
    const compressStatQuality = document.getElementById('compressStatQuality');
    const compressStatDuration = document.getElementById('compressStatDuration');

    // View Tabs & Zoom
    const compressViewTabs = document.querySelectorAll('[data-compress-mode]');
    const btnCompressZoomFit = document.getElementById('btnCompressZoomFit');
    const btnCompressZoomToggle = document.getElementById('btnCompressZoomToggle');

    // Single Actions
    const btnDownloadCompressed = document.getElementById('btnDownloadCompressed');
    const btnSaveCompressToDownloads = document.getElementById('btnSaveCompressToDownloads');
    const btnResetCompress = document.getElementById('btnResetCompress');

    // State Variables for Compressor
    let selectedCompressFiles = [];
    let currentCompressSourceFilename = null;
    let currentCompressSampleId = null;
    let isCompressProcessing = false;
    let currentCompressBatchData = null;
    let currentSingleCompressItem = null;
    let isCompressDragging = false;
    let isCompressZoomed = false;

    // File Upload & Drag-and-Drop
    if (compressDropZone) {
        compressDropZone.addEventListener('click', (e) => {
            if (e.target !== btnRemoveCompressFile && !btnRemoveCompressFile.contains(e.target)) {
                compressFileInput.click();
            }
        });

        compressFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleCompressFilesSelect(e.target.files);
            }
        });

        ['dragenter', 'dragover'].forEach(evt => {
            compressDropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                compressDropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(evt => {
            compressDropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                compressDropZone.classList.remove('dragover');
            });
        });

        compressDropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt && dt.files && dt.files.length > 0) {
                handleCompressFilesSelect(dt.files);
            }
        });
    }

    if (btnAddMoreCompressFiles) {
        btnAddMoreCompressFiles.addEventListener('click', (e) => {
            e.stopPropagation();
            compressFileInput.click();
        });
    }

    if (btnClearCompressFiles) {
        btnClearCompressFiles.addEventListener('click', (e) => {
            e.stopPropagation();
            resetCompressInput();
        });
    }

    // Clipboard Paste for Compressor
    document.addEventListener('paste', (e) => {
        if (!viewCompressor || viewCompressor.classList.contains('hidden')) return;
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;

        const pastedFiles = [];
        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                const blob = items[i].getAsFile();
                if (blob) {
                    const ext = blob.type.split('/')[1] || 'png';
                    const file = new File([blob], `pasted_compress_${Date.now()}_${i}.${ext}`, { type: blob.type });
                    pastedFiles.push(file);
                }
            }
        }
        if (pastedFiles.length > 0) {
            handleCompressFilesSelect(pastedFiles);
            showToast(`📋 Đã dán ${pastedFiles.length} ảnh từ Clipboard để nén!`);
        }
    });

    function handleCompressFilesSelect(filesList) {
        currentCompressSourceFilename = null;
        currentCompressSampleId = null;

        const allowed = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];
        const newFiles = Array.from(filesList).filter(f => {
            return allowed.some(type => f.type.includes(type.split('/')[1])) || f.name.match(/\.(jpg|jpeg|png|webp|bmp|jfif)$/i);
        });

        if (newFiles.length === 0) {
            showToast('Vui lòng chọn các tệp ảnh hợp lệ (PNG, JPG, WebP, BMP).', 'error');
            return;
        }

        selectedCompressFiles = selectedCompressFiles.concat(newFiles);

        if (selectedCompressFiles.length === 1) {
            // Hiển thị dạng 1 ảnh
            const file = selectedCompressFiles[0];
            const reader = new FileReader();
            reader.onload = (e) => {
                compressThumb.src = e.target.result;
                compressFileName.textContent = file.name;
                const sizeStr = file.size > 1024 * 1024 
                    ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` 
                    : `${Math.round(file.size / 1024)} KB`;

                const img = new Image();
                img.onload = () => {
                    compressFileDims.textContent = `${img.width} x ${img.height} · ${sizeStr}`;
                };
                img.src = e.target.result;

                compressDropPrompt.classList.add('hidden');
                compressPreviewWrapper.classList.remove('hidden');
                compressFilesListWrapper.classList.add('hidden');
                updateCompressButtonState();
            };
            reader.readAsDataURL(file);
        } else {
            // Hiển thị danh sách nhiều ảnh
            compressDropPrompt.classList.add('hidden');
            compressPreviewWrapper.classList.add('hidden');
            compressFilesListWrapper.classList.remove('hidden');
            renderCompressFilesList();
            updateCompressButtonState();
        }
    }

    function renderCompressFilesList() {
        if (!compressFilesGrid) return;
        compressFilesGrid.innerHTML = '';
        compressSelectedCount.textContent = selectedCompressFiles.length;

        selectedCompressFiles.forEach((file, index) => {
            const card = document.createElement('div');
            card.className = 'batch-file-mini-card';
            const sizeStr = file.size > 1024 * 1024 
                ? `${(file.size / (1024 * 1024)).toFixed(1)} MB` 
                : `${Math.round(file.size / 1024)} KB`;

            card.innerHTML = `
                <img src="" alt="${file.name}" class="mini-thumb">
                <div class="mini-meta">
                    <span class="mini-name" title="${file.name}">${file.name}</span>
                    <span class="mini-size">${sizeStr}</span>
                </div>
                <button type="button" class="btn-remove-mini" title="Bỏ ảnh này">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            `;

            const imgEl = card.querySelector('.mini-thumb');
            const reader = new FileReader();
            reader.onload = (e) => { imgEl.src = e.target.result; };
            reader.readAsDataURL(file);

            const removeBtn = card.querySelector('.btn-remove-mini');
            removeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                selectedCompressFiles.splice(index, 1);
                if (selectedCompressFiles.length === 0) {
                    resetCompressInput();
                } else if (selectedCompressFiles.length === 1) {
                    handleCompressFilesSelect(selectedCompressFiles);
                } else {
                    renderCompressFilesList();
                    updateCompressButtonState();
                }
            });

            compressFilesGrid.appendChild(card);
        });
    }

    if (btnRemoveCompressFile) {
        btnRemoveCompressFile.addEventListener('click', (e) => {
            e.stopPropagation();
            resetCompressInput();
        });
    }

    function resetCompressInput() {
        selectedCompressFiles = [];
        currentCompressSourceFilename = null;
        currentCompressSampleId = null;
        compressFileInput.value = '';
        compressThumb.src = '';
        compressDropPrompt.classList.remove('hidden');
        compressPreviewWrapper.classList.add('hidden');
        compressFilesListWrapper.classList.add('hidden');
        updateCompressButtonState();
    }

    // Reuse from previous sessions/tabs
    if (btnReuseForCompress) {
        btnReuseForCompress.addEventListener('click', () => {
            if (currentResultData && currentResultData.filename) {
                selectedCompressFiles = [];
                currentCompressSourceFilename = currentResultData.filename;
                currentCompressSampleId = null;

                compressThumb.src = currentResultData.enhanced_url;
                compressFileName.textContent = `Vừa làm nét: ${currentResultData.filename}`;
                compressFileDims.textContent = `${currentResultData.stats.final_width} x ${currentResultData.stats.final_height} · ${currentResultData.file_sizes.enhanced_mb} MB`;

                compressDropPrompt.classList.add('hidden');
                compressPreviewWrapper.classList.remove('hidden');
                compressFilesListWrapper.classList.add('hidden');
                updateCompressButtonState();
                showToast('Đã nạp ảnh vừa làm nét để nén.');
            } else {
                showToast('Chưa có ảnh nào vừa được xử lý gần đây!', 'error');
            }
        });
    }

    // Samples for Compressor
    compressSampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const sampleId = btn.getAttribute('data-sample');
            currentCompressSampleId = sampleId;
            selectedCompressFiles = [];
            currentCompressSourceFilename = null;

            const sampleUrl = sampleId === 'portrait' ? '/static/samples/sample_portrait_lowres.jpg' : '/static/samples/sample_anime_lowres.jpg';
            compressThumb.src = sampleUrl;
            compressFileName.textContent = `Ảnh mẫu: ${sampleId}.jpg`;
            compressFileDims.textContent = 'Ảnh mẫu thử nghiệm';

            compressDropPrompt.classList.add('hidden');
            compressPreviewWrapper.classList.remove('hidden');
            compressFilesListWrapper.classList.add('hidden');
            updateCompressButtonState();
            showToast(`Đã chọn ảnh mẫu ${sampleId}.`);
        });
    });

    // Preset MB buttons
    presetTagsMb.forEach(btn => {
        btn.addEventListener('click', () => {
            presetTagsMb.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const mb = btn.getAttribute('data-mb');
            targetMbInput.value = mb;
            updateCompressButtonState();
        });
    });

    if (targetMbInput) {
        targetMbInput.addEventListener('input', () => {
            const val = parseFloat(targetMbInput.value);
            presetTagsMb.forEach(b => {
                if (parseFloat(b.getAttribute('data-mb')) === val) {
                    b.classList.add('active');
                } else {
                    b.classList.remove('active');
                }
            });
            updateCompressButtonState();
        });
    }

    // Format selection
    compressFmtCards.forEach(card => {
        card.addEventListener('click', () => {
            compressFmtCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
            const radio = card.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;
        });
    });

    function updateCompressButtonState() {
        const count = selectedCompressFiles.length || (currentCompressSourceFilename || currentCompressSampleId ? 1 : 0);
        const rawMb = String(targetMbInput.value || '').replace(',', '.').trim();
        const targetMb = parseFloat(rawMb) || 1.0;

        if (count > 1) {
            btnRunCompress.disabled = false;
            btnRunCompressText.textContent = `Bắt Đầu Nén Hàng Loạt (${count} ảnh) Xuống ${targetMb} MB`;
        } else if (count === 1) {
            btnRunCompress.disabled = false;
            btnRunCompressText.textContent = `Bắt Đầu Nén Xuống ${targetMb} MB`;
        } else {
            btnRunCompress.disabled = true;
            btnRunCompressText.textContent = `Bắt Đầu Nén Xuống ${targetMb} MB`;
        }
    }

    // Run Compression (Supports Single & Batch)
    if (btnRunCompress) {
        btnRunCompress.addEventListener('click', async () => {
            if (isCompressProcessing) return;
            const rawMb = String(targetMbInput.value || '').replace(',', '.').trim();
            const targetMb = parseFloat(rawMb);
            if (isNaN(targetMb) || targetMb < 0.02 || targetMb > 500) {
                showToast('Vui lòng nhập mức MB hợp lệ (từ 0.05 đến 100 MB).', 'error');
                return;
            }

            const selectedFmt = document.querySelector('input[name="compressFormat"]:checked')?.value || 'auto';
            const count = selectedCompressFiles.length || (currentCompressSourceFilename || currentCompressSampleId ? 1 : 0);

            if (count === 0) {
                showToast('Vui lòng chọn ít nhất 1 ảnh để nén.', 'error');
                return;
            }

            // Show Processing State
            isCompressProcessing = true;
            btnRunCompress.disabled = true;
            compressEmptyState.classList.add('hidden');
            compressResultContainer.classList.add('hidden');
            compressBatchResultContainer.classList.add('hidden');
            compressProcessingState.classList.remove('hidden');

            compressProcessTitle.textContent = count > 1 
                ? `Đang Nén Hàng Loạt ${count} Ảnh Xuống ${targetMb} MB...`
                : `Đang Nén Xuống Mức ${targetMb} MB...`;
            compressProcessSub.textContent = `Giữ nguyên 100% kích thước gốc (Width x Height), bảo toàn chi tiết và tên ảnh gốc...`;

            try {
                const formData = new FormData();
                formData.append('target_mb', targetMb);
                formData.append('format_choice', selectedFmt);
                formData.append('keep_original_resolution', chkKeepOriginalResolution ? chkKeepOriginalResolution.checked : true);

                if (selectedCompressFiles.length > 0) {
                    selectedCompressFiles.forEach(file => {
                        formData.append('images', file);
                    });
                } else if (currentCompressSourceFilename) {
                    formData.append('source_filename', currentCompressSourceFilename);
                } else if (currentCompressSampleId) {
                    formData.append('sample_id', currentCompressSampleId);
                }

                const res = await fetch('/api/batch-compress', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();

                if (data.status === 'success') {
                    currentCompressBatchData = data;

                    if (data.total_files > 1) {
                        displayBatchCompressResult(data);
                        showToast(`✅ Đã nén thành công trọn bộ ${data.total_files} ảnh! Giảm ${data.total_reduction_percent}%.`);
                    } else if (data.total_files === 1 && data.images[0]) {
                        // 1 ảnh: hiển thị thanh trượt so sánh Before/After chi tiết
                        displaySingleCompressResult(data.images[0], data);
                        showToast(`✅ Đã nén thành công! Giảm ${data.images[0].reduction_percent}% (Đạt ${data.images[0].final_size_mb} MB).`);
                    }
                } else {
                    throw new Error(data.message || 'Nén ảnh thất bại');
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
                compressProcessingState.classList.add('hidden');
                compressEmptyState.classList.remove('hidden');
            } finally {
                isCompressProcessing = false;
                btnRunCompress.disabled = false;
            }
        });
    }

    // Display Batch Compress Result Gallery
    function displayBatchCompressResult(data) {
        compressProcessingState.classList.add('hidden');
        compressResultContainer.classList.add('hidden');
        compressBatchResultContainer.classList.remove('hidden');

        compressZipTitle.textContent = data.zip_filename;
        compressBatchResultCount.textContent = data.total_files;
        compressBatchReduction.textContent = `${data.total_reduction_percent}%`;
        compressBatchZipSize.textContent = `${data.zip_size_mb} MB`;
        compressBatchCountText.textContent = data.total_files;

        // Render Cards in Grid
        compressResultsGrid.innerHTML = '';
        data.images.forEach(item => {
            const card = document.createElement('div');
            card.className = 'batch-result-card';
            const isOrigDims = (item.final_w === item.orig_w && item.final_h === item.orig_h);
            const dimsText = isOrigDims 
                ? `${item.orig_w}x${item.orig_h} (100% Nguyên Bản)` 
                : `${item.final_w}x${item.final_h} (${Math.round((item.final_w / item.orig_w) * 100)}%)`;

            card.innerHTML = `
                <div class="batch-result-img-box">
                    <img src="${item.url}?t=${Date.now()}" alt="${item.filename}" class="batch-result-img" loading="lazy">
                </div>
                <div class="batch-result-info">
                    <div class="batch-result-filename" title="${item.filename}">${item.filename}</div>
                    <div class="batch-result-dims">
                        <i class="fa-solid fa-lock text-cyan"></i>
                        <span>${dimsText}</span>
                    </div>
                    <div class="batch-result-bottom">
                        <span class="batch-result-filesize">${item.orig_size_mb} MB ➔ <strong>${item.final_size_mb} MB</strong> (-${item.reduction_percent}%)</span>
                        <div class="batch-card-actions">
                            <button type="button" class="btn-download-single-file" title="Tải lẻ ảnh này về máy">
                                <i class="fa-solid fa-download"></i> Tải Lẻ
                            </button>
                            <button type="button" class="btn-save-single-downloads" title="Lưu trực tiếp vào thư mục Downloads của Windows">
                                <i class="fa-solid fa-folder-arrow-down"></i> Lưu Downloads
                            </button>
                        </div>
                    </div>
                </div>
            `;

            // Download single file
            const dlBtn = card.querySelector('.btn-download-single-file');
            dlBtn.addEventListener('click', () => {
                triggerDownload(item.download_url, item.filename);
            });

            // Save single file directly to Windows Downloads
            const saveBtn = card.querySelector('.btn-save-single-downloads');
            saveBtn.addEventListener('click', async () => {
                showToast(`Đang lưu ảnh ${item.filename} vào Downloads...`);
                try {
                    const fd = new FormData();
                    fd.append('batch_id', item.batch_id || data.batch_id);
                    fd.append('filename', item.filename);
                    const res = await fetch('/api/save-compress-item-to-downloads', {
                        method: 'POST',
                        body: fd
                    });
                    const resData = await res.json();
                    if (resData.status === 'success') {
                        showToast(`✅ Đã lưu trực tiếp vào Downloads: ${resData.filename}`);
                    } else {
                        throw new Error(resData.message);
                    }
                } catch (e) {
                    showToast(`Lỗi: ${e.message}`, 'error');
                }
            });

            compressResultsGrid.appendChild(card);
        });

        compressBatchResultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // Display Single Compress Result with Interactive Slider
    function displaySingleCompressResult(item, batchData) {
        currentSingleCompressItem = item;
        compressProcessingState.classList.add('hidden');
        compressBatchResultContainer.classList.add('hidden');
        compressResultContainer.classList.remove('hidden');

        // Image URLs
        compressImgResult.src = `${item.url}?t=${Date.now()}`;
        compressImgOriginal.src = `${item.orig_url || item.url}?t=${Date.now()}`;

        // Tag text
        compressTagBefore.textContent = `GỐC (${item.orig_size_mb} MB)`;
        compressTagAfter.textContent = `NÉN (${item.final_size_mb} MB)`;

        // Stats Bar
        compressStatOrigSize.textContent = `${item.orig_size_mb} MB`;
        compressStatNewSize.textContent = `${item.final_size_mb} MB`;
        compressStatReduction.textContent = `Giảm -${item.reduction_percent}%`;
        const isOrigDims = (item.final_w === item.orig_w && item.final_h === item.orig_h);
        compressStatQuality.textContent = isOrigDims
            ? `${item.orig_w}x${item.orig_h} (100% Nguyên Bản) · Q=${item.quality_used}`
            : `${item.final_w}x${item.final_h} (${Math.round((item.final_w / item.orig_w) * 100)}%) · Q=${item.quality_used}`;
        compressStatDuration.textContent = isOrigDims ? `⚡ 100% Kích Thước Gốc` : `⚡ Sắc Nét Tối Ưu`;

        compressImgResult.onload = () => {
            setCompressSliderPos(50);
        };
        setCompressSliderPos(50);
        compressResultContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // ZIP Download for Batch Compress
    if (btnDownloadCompressZip) {
        btnDownloadCompressZip.addEventListener('click', () => {
            if (!currentCompressBatchData) return;
            triggerDownload(currentCompressBatchData.zip_url, currentCompressBatchData.zip_filename);
            showToast(`📦 Đang tải file ZIP: ${currentCompressBatchData.zip_filename}`);
        });
    }

    // Save ZIP Directly to Downloads Folder
    if (btnSaveCompressZipToDownloads) {
        btnSaveCompressZipToDownloads.addEventListener('click', async () => {
            if (!currentCompressBatchData) return;
            showToast('Đang lưu tệp ZIP vào thư mục Downloads của máy...');
            try {
                const fd = new FormData();
                fd.append('filename', currentCompressBatchData.zip_filename);
                const res = await fetch('/api/save-compress-zip-to-downloads', {
                    method: 'POST',
                    body: fd
                });
                const d = await res.json();
                if (d.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp file ZIP vào Downloads: ${d.filename}`);
                } else {
                    throw new Error(d.message);
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    if (btnResetCompressBatch) {
        btnResetCompressBatch.addEventListener('click', () => {
            compressBatchResultContainer.classList.add('hidden');
            compressEmptyState.classList.remove('hidden');
            resetCompressInput();
        });
    }

    // Slider Dragging for Compressor Single View
    function setCompressSliderPos(percentage) {
        percentage = Math.max(0, Math.min(100, percentage));
        if (compressSliderBox) {
            compressSliderBox.style.setProperty('--slider-pos', `${percentage}%`);
        }
        compressSliderClip.style.clipPath = `inset(0 ${100 - percentage}% 0 0)`;
        compressSliderHandle.style.left = `${percentage}%`;
    }

    if (compressSliderWrapper) {
        const onDragMove = (e) => {
            if (!isCompressDragging) return;
            const rect = (compressSliderBox || compressSliderWrapper).getBoundingClientRect();
            const clientX = e.clientX || (e.touches && e.touches[0].clientX);
            if (clientX === undefined) return;
            const offsetX = clientX - rect.left;
            const pct = (offsetX / rect.width) * 100;
            setCompressSliderPos(pct);
        };

        const onDragEnd = () => {
            isCompressDragging = false;
            document.removeEventListener('mousemove', onDragMove);
            document.removeEventListener('mouseup', onDragEnd);
            document.removeEventListener('touchmove', onDragMove);
            document.removeEventListener('touchend', onDragEnd);
        };

        const onDragStart = (e) => {
            isCompressDragging = true;
            document.addEventListener('mousemove', onDragMove);
            document.addEventListener('mouseup', onDragEnd);
            document.addEventListener('touchmove', onDragMove);
            document.addEventListener('touchend', onDragEnd);
            onDragMove(e);
        };

        compressSliderHandle.addEventListener('mousedown', onDragStart);
        compressSliderHandle.addEventListener('touchstart', onDragStart);

        compressSliderWrapper.addEventListener('click', (e) => {
            if (e.target === compressSliderHandle || compressSliderHandle.contains(e.target)) return;
            const rect = (compressSliderBox || compressSliderWrapper).getBoundingClientRect();
            const clientX = e.clientX || (e.touches && e.touches[0].clientX);
            if (clientX === undefined) return;
            const pct = ((clientX - rect.left) / rect.width) * 100;
            setCompressSliderPos(pct);
        });
    }

    // View Mode Tabs for Compressor
    compressViewTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            compressViewTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            const mode = tab.getAttribute('data-compress-mode');

            if (mode === 'slider') {
                compressSliderClip.style.display = 'block';
                compressSliderHandle.style.display = 'flex';
                compressImgResult.onload = () => {
            setCompressSliderPos(50);
        };
        setCompressSliderPos(50);
            } else if (mode === 'compressed') {
                compressSliderClip.style.display = 'block';
                compressSliderHandle.style.display = 'none';
                setCompressSliderPos(0);
            } else if (mode === 'original') {
                compressSliderClip.style.display = 'block';
                compressSliderHandle.style.display = 'none';
                setCompressSliderPos(100);
            }
        });
    });

    // Zoom Controls for Compressor
    if (btnCompressZoomToggle) {
        btnCompressZoomToggle.addEventListener('click', () => {
            isCompressZoomed = !isCompressZoomed;
            if (isCompressZoomed) {
                compressImgResult.style.transform = 'scale(1.5)';
                compressImgOriginal.style.transform = 'scale(1.5)';
                btnCompressZoomToggle.classList.add('active');
                showToast('Đang phóng to 150% để soi cận cảnh chi tiết.');
            } else {
                compressImgResult.style.transform = 'scale(1)';
                compressImgOriginal.style.transform = 'scale(1)';
                btnCompressZoomToggle.classList.remove('active');
            }
        });
    }

    if (btnCompressZoomFit) {
        btnCompressZoomFit.addEventListener('click', () => {
            isCompressZoomed = false;
            compressImgResult.style.transform = 'scale(1)';
            compressImgOriginal.style.transform = 'scale(1)';
            btnCompressZoomToggle.classList.remove('active');
        });
    }

    // Single Download Actions with Original Filename
    if (btnDownloadCompressed) {
        btnDownloadCompressed.addEventListener('click', () => {
            if (!currentSingleCompressItem) return;
            triggerDownload(currentSingleCompressItem.download_url, currentSingleCompressItem.filename);
        });
    }

    if (btnSaveCompressToDownloads) {
        btnSaveCompressToDownloads.addEventListener('click', async () => {
            if (!currentSingleCompressItem) return;
            showToast(`Đang lưu ảnh ${currentSingleCompressItem.filename} vào Downloads...`);
            try {
                const formData = new FormData();
                formData.append('batch_id', currentSingleCompressItem.batch_id || (currentCompressBatchData && currentCompressBatchData.batch_id));
                formData.append('filename', currentSingleCompressItem.filename);
                const res = await fetch('/api/save-compress-item-to-downloads', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp vào Downloads: ${data.filename}`);
                } else {
                    throw new Error(data.message);
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    if (btnResetCompress) {
        btnResetCompress.addEventListener('click', () => {
            compressResultContainer.classList.add('hidden');
            compressEmptyState.classList.remove('hidden');
            resetCompressInput();
        });
    }

    // ==========================================
    // 13. AI IMAGE GENERATOR (T2I & I2I) CLIENT LOGIC
    // ==========================================
    let currentGenMode = 't2i';
    let currentGenFile = null;
    let currentGenSampleId = null;
    let currentGenSourceFilename = null;
    let currentGenResult = null;
    let genTimerInterval = null;
    let isGenProcessing = false;

    // DOM Elements for Generator
    const btnModeT2I = document.getElementById('btnModeT2I');
    const btnModeI2I = document.getElementById('btnModeI2I');
    const genI2iSection = document.getElementById('genI2iSection');
    const genPromptStepBadge = document.getElementById('genPromptStepBadge');
    const genSettingsStepBadge = document.getElementById('genSettingsStepBadge');

    // I2I Upload
    const genDropZone = document.getElementById('genDropZone');
    const genFileInput = document.getElementById('genFileInput');
    const genDropPrompt = document.getElementById('genDropPrompt');
    const genUploadPreviewWrapper = document.getElementById('genUploadPreviewWrapper');
    const genThumb = document.getElementById('genThumb');
    const genFileName = document.getElementById('genFileName');
    const genFileDims = document.getElementById('genFileDims');
    const btnRemoveGenFile = document.getElementById('btnRemoveGenFile');
    const genReuseWrapper = document.getElementById('genReuseWrapper');
    const btnReuseEnhancedForI2i = document.getElementById('btnReuseEnhancedForI2i');
    const genSampleBtns = document.querySelectorAll('.gen-sample-btn');

    // Strength & Sliders
    const genStrength = document.getElementById('genStrength');
    const genStrengthVal = document.getElementById('genStrengthVal');
    const genStrengthHint = document.getElementById('genStrengthHint');

    // Prompt & Presets
    const genPrompt = document.getElementById('genPrompt');
    const btnRandomPrompt = document.getElementById('btnRandomPrompt');
    const btnClearPrompt = document.getElementById('btnClearPrompt');
    const promptChips = document.querySelectorAll('.prompt-chip');
    const genStylePreset = document.getElementById('genStylePreset');
    const genNegativePrompt = document.getElementById('genNegativePrompt');

    // Settings
    const genModelSelect = document.getElementById('genModelSelect');
    const genModelHint = document.getElementById('genModelHint');
    const genRatioRadios = document.querySelectorAll('input[name="genAspectRatio"]');
    const genRatioPills = document.querySelectorAll('.ratio-pill');
    const genRatioAutoPill = document.getElementById('genRatioAutoPill');
    const genRatio11Dims = document.getElementById('genRatio11Dims');
    const genSteps = document.getElementById('genSteps');
    const genStepsVal = document.getElementById('genStepsVal');
    const genCfg = document.getElementById('genCfg');
    const genCfgVal = document.getElementById('genCfgVal');
    const genSeed = document.getElementById('genSeed');

    let genDefaultModelId = 'RunDiffusion/Juggernaut-XL-v9';
    let genModelsMap = {};
    let lastT2IRatio = '1:1';

    // Action & States
    const btnGenerate = document.getElementById('btnGenerate');
    const btnGenerateText = document.getElementById('btnGenerateText');
    const genSpinner = document.getElementById('genSpinner');
    const genBtnIcon = document.getElementById('genBtnIcon');

    const genEmptyState = document.getElementById('genEmptyState');
    const genProcessingState = document.getElementById('genProcessingState');
    const genResultContainer = document.getElementById('genResultContainer');
    const genProcessingStatusText = document.getElementById('genProcessingStatusText');
    const genProcessingSubText = document.getElementById('genProcessingSubText');
    const genProcessingTimer = document.getElementById('genProcessingTimer');

    // Result & Workflow
    const genResultImg = document.getElementById('genResultImg');
    const genResultModeTag = document.getElementById('genResultModeTag');
    const genResultDimsTag = document.getElementById('genResultDimsTag');
    const genStatResolution = document.getElementById('genStatResolution');
    const genStatFilesize = document.getElementById('genStatFilesize');
    const genStatDuration = document.getElementById('genStatDuration');
    const genStatSeed = document.getElementById('genStatSeed');

    const btnGenZoomToggle = document.getElementById('btnGenZoomToggle');
    const btnGenReset = document.getElementById('btnGenReset');
    const btnDownloadGenPng = document.getElementById('btnDownloadGenPng');
    const btnDownloadGenJpg = document.getElementById('btnDownloadGenJpg');
    const btnSaveGenToDownloads = document.getElementById('btnSaveGenToDownloads');

    const btnSendToEnhancer = document.getElementById('btnSendToEnhancer');
    const btnSendToAspect = document.getElementById('btnSendToAspect');
    const btnSendToCompressor = document.getElementById('btnSendToCompressor');
    const btnUseForNextI2i = document.getElementById('btnUseForNextI2i');

    const btnTranslateAndTunePrompt = document.getElementById('btnTranslateAndTunePrompt');
    const promptTunePanel = document.getElementById('promptTunePanel');
    const btnCloseTunePanel = document.getElementById('btnCloseTunePanel');
    const tuneEnglishPrompt = document.getElementById('tuneEnglishPrompt');
    const tuneAppliedStyleTag = document.getElementById('tuneAppliedStyleTag');
    const tuneNegativeDisplay = document.getElementById('tuneNegativeDisplay');
    const btnApplyTuneToMain = document.getElementById('btnApplyTuneToMain');
    const genAuditPromptEn = document.getElementById('genAuditPromptEn');

    // 1. Mode Switcher & Model Metadata Helpers (T2I vs I2I)
    function selectAspectRatio(ratioVal) {
        const targetRadio = document.querySelector(`input[name="genAspectRatio"][value="${ratioVal}"]`);
        if (targetRadio) {
            targetRadio.checked = true;
            if (ratioVal !== 'auto') {
                lastT2IRatio = ratioVal;
            }
        }
        genRatioPills.forEach(pill => {
            const r = pill.querySelector('input[type="radio"]');
            if (r) pill.classList.toggle('active', r.value === ratioVal);
        });
    }

    function updateStrengthHint(val) {
        const num = parseFloat(val);
        if (isNaN(num)) return;
        if (genStrengthVal) genStrengthVal.textContent = num.toFixed(2);
        if (genStrengthHint) {
            if (num <= 0.35) {
                genStrengthHint.innerHTML = `<b>${num.toFixed(2)} (Bảo toàn cao)</b>: Giữ tối đa đường nét, phong cách và màu sắc ảnh gốc, chỉ tinh chỉnh nhẹ.`;
            } else if (num <= 0.60) {
                genStrengthHint.innerHTML = `<b>${num.toFixed(2)} (Cân bằng - Khuyên dùng)</b>: Giữ trọn vẹn bố cục & phong cách ảnh gốc, nâng nét và bổ sung chi tiết sắc sảo theo Prompt.`;
            } else {
                genStrengthHint.innerHTML = `<b>${num.toFixed(2)} (Biến đổi mạnh)</b>: Sáng tạo lại chất liệu và chi tiết mạnh theo Prompt, vẫn giữ bố cục nguồn.`;
            }
        }
    }

    function syncGeneratorParamsForModel(modelId, applyDefaults = true) {
        const cfg = genModelsMap[modelId];
        const isSdxl = cfg ? cfg.type === 'sdxl' : !String(modelId || '').includes('v1-5');

        if (genRatio11Dims) {
            genRatio11Dims.textContent = isSdxl ? '1024 x 1024' : '512 x 512';
        }

        if (cfg) {
            if (genModelHint) {
                const statusBadge = cfg.is_cached
                    ? '<span style="color:#34d399; font-weight:600;">✓ Đã sẵn sàng trên máy</span>'
                    : '<span style="color:#fbbf24; font-weight:600;">⬇ Tự động tải lần đầu</span>';
                genModelHint.innerHTML = `${statusBadge} · <b>${cfg.scheduler_name || 'DPM++ 2M Karras'}</b> · ${cfg.eta_hint || '~18-24 giây'}<br>${cfg.desc || ''}`;
            }
            if (genProcessingSubText) {
                const archLabel = isSdxl ? 'SDXL FP16' : 'SD 1.5 FP16';
                genProcessingSubText.textContent = `Tính toán ${archLabel} trên GPU NVIDIA RTX 3060 · Dự kiến ${cfg.eta_hint || '~18-24 giây'}...`;
            }

            if (genSteps) {
                genSteps.min = cfg.min_steps ?? (cfg.is_distilled ? 4 : 10);
                genSteps.max = cfg.max_steps ?? 50;
                if (applyDefaults && cfg.default_steps !== undefined) {
                    genSteps.value = cfg.default_steps;
                    if (genStepsVal) genStepsVal.textContent = cfg.default_steps;
                }
            }
            if (genCfg) {
                genCfg.min = cfg.min_cfg ?? 1.0;
                genCfg.max = cfg.max_cfg ?? 15.0;
                if (applyDefaults && cfg.default_cfg !== undefined) {
                    genCfg.value = cfg.default_cfg;
                    if (genCfgVal) genCfgVal.textContent = parseFloat(cfg.default_cfg).toFixed(1);
                }
            }
            if (genStrength && applyDefaults && cfg.default_strength !== undefined) {
                genStrength.value = cfg.default_strength;
                updateStrengthHint(cfg.default_strength);
            }
        }
    }

    async function loadGeneratorMeta() {
        try {
            const res = await fetch('/api/generator-meta');
            const data = await res.json();
            if (data.status !== 'success' || !Array.isArray(data.models)) return;

            genDefaultModelId = data.default_model_id || 'RunDiffusion/Juggernaut-XL-v9';
            genModelsMap = {};
            data.models.forEach(m => {
                genModelsMap[m.id] = m;
            });

            if (genModelSelect) {
                const prevVal = genModelSelect.value;
                genModelSelect.innerHTML = '';
                data.models.forEach(m => {
                    const opt = document.createElement('option');
                    opt.value = m.id;
                    const cachedMark = m.is_cached ? ' ✓' : '';
                    opt.textContent = `${m.name}${cachedMark}`;
                    genModelSelect.appendChild(opt);
                });

                const targetId = genModelsMap[prevVal] ? prevVal : (genModelsMap[genDefaultModelId] ? genDefaultModelId : data.models[0]?.id);
                if (targetId) {
                    genModelSelect.value = targetId;
                    syncGeneratorParamsForModel(targetId, true);
                }
            }
        } catch (err) {
            console.warn('[Generator] Could not fetch generator-meta:', err);
        }
    }

    if (genModelSelect) {
        genModelSelect.addEventListener('change', (e) => {
            syncGeneratorParamsForModel(e.target.value, true);
        });
    }
    loadGeneratorMeta();

    function setGenMode(mode) {
        currentGenMode = mode;
        if (btnModeT2I) btnModeT2I.classList.toggle('active', mode === 't2i');
        if (btnModeI2I) btnModeI2I.classList.toggle('active', mode === 'i2i');

        if (genI2iSection) {
            genI2iSection.classList.toggle('hidden', mode !== 'i2i');
        }

        const currentCheckedRatio = document.querySelector('input[name="genAspectRatio"]:checked')?.value || '1:1';
        if (mode === 'i2i') {
            if (currentCheckedRatio !== 'auto') {
                lastT2IRatio = currentCheckedRatio;
            }
            if (genRatioAutoPill) genRatioAutoPill.classList.remove('hidden');
            selectAspectRatio('auto');
            if (genPromptStepBadge) genPromptStepBadge.textContent = '3';
            if (genSettingsStepBadge) genSettingsStepBadge.textContent = '4';
            if (btnGenerateText) btnGenerateText.textContent = 'BẮT ĐẦU BIẾN ĐỔI ẢNH (I2I · GPU RTX 3060)';
        } else {
            if (genRatioAutoPill) genRatioAutoPill.classList.add('hidden');
            if (currentCheckedRatio === 'auto') {
                selectAspectRatio(lastT2IRatio || '1:1');
            }
            if (genPromptStepBadge) genPromptStepBadge.textContent = '2';
            if (genSettingsStepBadge) genSettingsStepBadge.textContent = '3';
            if (btnGenerateText) btnGenerateText.textContent = 'BẮT ĐẦU TẠO ẢNH AI (T2I · GPU RTX 3060)';
        }
    }
    window.setGenMode = setGenMode;

    if (btnModeT2I) btnModeT2I.addEventListener('click', () => setGenMode('t2i'));
    if (btnModeI2I) btnModeI2I.addEventListener('click', () => setGenMode('i2i'));

    // 2. I2I File Handling
    function handleGenFileSelect(file) {
        if (!file || !file.type.match('image.*')) {
            showToast('Vui lòng chọn tệp hình ảnh hợp lệ (PNG, JPG, WEBP)!', 'error');
            return;
        }

        currentGenFile = file;
        currentGenSampleId = null;
        currentGenSourceFilename = null;

        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => {
                if (genThumb) genThumb.src = e.target.result;
                if (genFileName) genFileName.textContent = file.name;
                const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
                if (genFileDims) genFileDims.textContent = `${img.naturalWidth} x ${img.naturalHeight} · ${sizeMb} MB`;

                if (genDropPrompt) genDropPrompt.classList.add('hidden');
                if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.remove('hidden');
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }

    function resetGenFileInput() {
        currentGenFile = null;
        currentGenSampleId = null;
        currentGenSourceFilename = null;
        if (genFileInput) genFileInput.value = '';
        if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.add('hidden');
        if (genDropPrompt) genDropPrompt.classList.remove('hidden');
    }

    if (genDropZone) {
        genDropZone.addEventListener('click', (e) => {
            if (e.target !== btnRemoveGenFile && !btnRemoveGenFile?.contains(e.target)) {
                genFileInput?.click();
            }
        });

        ['dragenter', 'dragover'].forEach(name => {
            genDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                genDropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(name => {
            genDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                genDropZone.classList.remove('dragover');
            });
        });

        genDropZone.addEventListener('drop', (e) => {
            if (e.dataTransfer?.files?.[0]) {
                handleGenFileSelect(e.dataTransfer.files[0]);
            }
        });
    }

    if (genFileInput) {
        genFileInput.addEventListener('change', (e) => {
            if (e.target.files?.[0]) {
                handleGenFileSelect(e.target.files[0]);
            }
        });
    }

    if (btnRemoveGenFile) {
        btnRemoveGenFile.addEventListener('click', (e) => {
            e.stopPropagation();
            resetGenFileInput();
        });
    }

    // I2I Sample Buttons
    genSampleBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const sampleId = btn.dataset.sample;
            currentGenSampleId = sampleId;
            currentGenFile = null;
            currentGenSourceFilename = null;

            const sampleImgUrl = sampleId === 'anime' ? '/static/samples/sample_anime_lowres.jpg' : '/static/samples/sample_portrait_lowres.jpg';
            if (genThumb) genThumb.src = sampleImgUrl;
            if (genFileName) genFileName.textContent = `Ảnh mẫu (${sampleId})`;
            if (genFileDims) genFileDims.textContent = 'Mẫu thử chuẩn độ phân giải AI';

            if (genDropPrompt) genDropPrompt.classList.add('hidden');
            if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.remove('hidden');
            showToast(`Đã chọn ảnh mẫu ${sampleId} cho I2I`);
        });
    });

    // Reuse enhanced button
    if (btnReuseEnhancedForI2i) {
        btnReuseEnhancedForI2i.addEventListener('click', () => {
            if (!currentResultData) {
                showToast('Chưa có ảnh nào được làm nét gần đây!', 'error');
                return;
            }
            currentGenSourceFilename = currentResultData.filename;
            currentGenFile = null;
            currentGenSampleId = null;

            if (genThumb) genThumb.src = currentResultData.enhanced_url;
            if (genFileName) genFileName.textContent = currentResultData.filename;
            if (genFileDims) genFileDims.textContent = `${currentResultData.stats?.final_width} x ${currentResultData.stats?.final_height} · ${currentResultData.file_sizes?.enhanced_mb || 0} MB`;

            if (genDropPrompt) genDropPrompt.classList.add('hidden');
            if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.remove('hidden');
            showToast('Đã nạp ảnh vừa làm nét làm nguồn I2I');
        });
    }

    // Strength Slider & Hint
    if (genStrength) {
        genStrength.addEventListener('input', (e) => {
            updateStrengthHint(e.target.value);
        });
    }

    // 3. Prompt Inspiration & Randomizer
    if (btnRandomPrompt) {
        btnRandomPrompt.addEventListener('click', async () => {
            try {
                const res = await fetch('/api/generator-random-prompt');
                const data = await res.json();
                if (data.status === 'success' && data.data) {
                    const item = data.data;
                    if (genPrompt) genPrompt.value = item.prompt;
                    if (genStylePreset && item.style) genStylePreset.value = item.style;
                    if (item.ratio) {
                        const targetRadio = document.querySelector(`input[name="genAspectRatio"][value="${item.ratio}"]`);
                        if (targetRadio) {
                            targetRadio.checked = true;
                            genRatioPills.forEach(p => p.classList.remove('active'));
                            targetRadio.closest('.ratio-pill')?.classList.add('active');
                        }
                    }
                    showToast('🎲 Đã nạp gợi ý Prompt độc đáo!');
                }
            } catch (err) {
                console.error(err);
            }
        });
    }

    if (btnClearPrompt) {
        btnClearPrompt.addEventListener('click', () => {
            if (genPrompt) genPrompt.value = '';
            genPrompt?.focus();
        });
    }

    // Live Prompt Tuning & Inspection
    if (btnTranslateAndTunePrompt) {
        btnTranslateAndTunePrompt.addEventListener('click', async () => {
            const promptText = genPrompt?.value?.trim() || '';
            if (!promptText) {
                showToast('Vui lòng nhập mô tả ảnh (Prompt) trước khi tinh chỉnh!', 'error');
                genPrompt?.focus();
                return;
            }

            btnTranslateAndTunePrompt.disabled = true;
            btnTranslateAndTunePrompt.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang Dịch & Tinh Chỉnh...';

            try {
                const res = await fetch('/api/translate-prompt', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        prompt: promptText,
                        style_preset: genStylePreset?.value || 'auto',
                        model_id: genModelSelect?.value || genDefaultModelId,
                        negative_prompt: genNegativePrompt?.value?.trim() || ''
                    })
                });
                const data = await res.json();
                if (data.status !== 'success') {
                    throw new Error(data.message || 'Lỗi dịch prompt');
                }

                if (tuneEnglishPrompt) tuneEnglishPrompt.value = data.data.translated;
                if (tuneAppliedStyleTag) tuneAppliedStyleTag.textContent = data.data.effective_style;
                if (tuneNegativeDisplay) tuneNegativeDisplay.textContent = data.data.full_negative;

                if (promptTunePanel) promptTunePanel.classList.remove('hidden');
                showToast('✨ Đã dịch và tối ưu Prompt tiếng Anh! Bạn có thể chỉnh sửa trực tiếp bên dưới.');
            } catch (err) {
                console.error(err);
                showToast(`Lỗi tinh chỉnh prompt: ${err.message}`, 'error');
            } finally {
                btnTranslateAndTunePrompt.disabled = false;
                btnTranslateAndTunePrompt.innerHTML = '<i class="fa-solid fa-language"></i> ✨ Tinh Chỉnh & Dịch';
            }
        });
    }

    if (btnCloseTunePanel && promptTunePanel) {
        btnCloseTunePanel.addEventListener('click', () => {
            promptTunePanel.classList.add('hidden');
        });
    }

    if (btnApplyTuneToMain && promptTunePanel && genPrompt && tuneEnglishPrompt) {
        btnApplyTuneToMain.addEventListener('click', () => {
            genPrompt.value = tuneEnglishPrompt.value;
            promptTunePanel.classList.add('hidden');
            showToast('✅ Đã nạp Prompt tiếng Anh vào ô nhập liệu chính!');
        });
    }

    promptChips.forEach(chip => {
        chip.addEventListener('click', () => {
            if (genPrompt) genPrompt.value = chip.dataset.prompt || '';
            if (genStylePreset && chip.dataset.style) genStylePreset.value = chip.dataset.style;
            showToast(`Đã chọn prompt: ${chip.textContent}`);
        });
    });

    // Ratio Pills
    genRatioRadios.forEach(radio => {
        radio.addEventListener('change', () => {
            if (radio.checked && radio.value !== 'auto') {
                lastT2IRatio = radio.value;
            }
            genRatioPills.forEach(p => p.classList.remove('active'));
            radio.closest('.ratio-pill')?.classList.add('active');
        });
    });

    // Sliders
    if (genSteps) {
        genSteps.addEventListener('input', (e) => {
            if (genStepsVal) genStepsVal.textContent = e.target.value;
        });
    }
    if (genCfg) {
        genCfg.addEventListener('input', (e) => {
            if (genCfgVal) genCfgVal.textContent = parseFloat(e.target.value).toFixed(1);
        });
    }

    // Zoom Toggle
    let isGenZoomed = false;
    if (btnGenZoomToggle && genResultImg) {
        btnGenZoomToggle.addEventListener('click', () => {
            isGenZoomed = !isGenZoomed;
            genResultImg.classList.toggle('zoomed', isGenZoomed);
            btnGenZoomToggle.classList.toggle('active', isGenZoomed);
        });

        genResultImg.addEventListener('click', () => {
            isGenZoomed = !isGenZoomed;
            genResultImg.classList.toggle('zoomed', isGenZoomed);
            btnGenZoomToggle.classList.toggle('active', isGenZoomed);
        });
    }

    if (btnGenReset) {
        btnGenReset.addEventListener('click', () => {
            if (genResultContainer) genResultContainer.classList.add('hidden');
            if (genEmptyState) genEmptyState.classList.remove('hidden');
        });
    }

    // 4. Generate Button Execution
    if (btnGenerate) {
        btnGenerate.addEventListener('click', async () => {
            if (isGenProcessing) return;

            const promptText = genPrompt?.value?.trim() || '';
            if (!promptText) {
                showToast('Vui lòng nhập mô tả ảnh (Prompt) để bắt đầu tạo!', 'error');
                genPrompt?.focus();
                return;
            }

            if (currentGenMode === 'i2i' && !currentGenFile && !currentGenSampleId && !currentGenSourceFilename) {
                showToast('Vui lòng tải lên một ảnh nguồn hoặc chọn ảnh mẫu cho chế độ Image-to-Image!', 'error');
                return;
            }

            // Prepare Form Data
            const formData = new FormData();
            formData.append('mode', currentGenMode);
            formData.append('prompt', promptText);
            formData.append('negative_prompt', genNegativePrompt?.value?.trim() || '');
            formData.append('style_preset', genStylePreset?.value || 'auto');
            formData.append('model_id', genModelSelect?.value || genDefaultModelId);

            const selectedRatio = document.querySelector('input[name="genAspectRatio"]:checked')?.value || (currentGenMode === 'i2i' ? 'auto' : '1:1');
            formData.append('aspect_ratio', selectedRatio);
            formData.append('steps', genSteps?.value || 24);
            formData.append('cfg_scale', genCfg?.value || 6.0);
            formData.append('seed', genSeed?.value || -1);

            if (currentGenMode === 'i2i') {
                formData.append('strength', genStrength?.value || 0.55);
                if (currentGenFile) {
                    formData.append('image', currentGenFile);
                } else if (currentGenSourceFilename) {
                    formData.append('source_filename', currentGenSourceFilename);
                } else if (currentGenSampleId) {
                    formData.append('sample_id', currentGenSampleId);
                }
            }

            // Set UI to processing
            isGenProcessing = true;
            btnGenerate.disabled = true;
            if (genSpinner) genSpinner.classList.remove('hidden');
            if (genBtnIcon) genBtnIcon.classList.add('hidden');
            if (btnGenerateText) btnGenerateText.textContent = 'ĐANG TÍNH TOÁN DIFFUSION TRÊN GPU...';

            if (genEmptyState) genEmptyState.classList.add('hidden');
            if (genResultContainer) genResultContainer.classList.add('hidden');
            if (genProcessingState) genProcessingState.classList.remove('hidden');

            const tStart = performance.now();
            if (genProcessingTimer) genProcessingTimer.textContent = '0.0s';
            if (genTimerInterval) clearInterval(genTimerInterval);
            genTimerInterval = setInterval(() => {
                const elapsed = ((performance.now() - tStart) / 1000).toFixed(1);
                if (genProcessingTimer) genProcessingTimer.textContent = `${elapsed}s`;
            }, 100);

            try {
                const res = await fetch('/api/generate-image', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();

                if (data.status !== 'success') {
                    throw new Error(data.message || 'Lỗi sinh ảnh từ server');
                }

                currentGenResult = data.data;
                const meta = currentGenResult.meta || {};

                // Update Result UI
                if (genResultImg) genResultImg.src = currentGenResult.result_url;
                if (genResultModeTag) genResultModeTag.textContent = (currentGenResult.mode || 'T2I').toUpperCase();
                if (genResultDimsTag) genResultDimsTag.textContent = `${meta.width || 1024} x ${meta.height || 1024}`;

                if (genStatResolution) genStatResolution.textContent = `${meta.width || 1024} x ${meta.height || 1024}`;
                if (genStatFilesize) genStatFilesize.textContent = `${currentGenResult.file_sizes?.result_kb || 0} KB`;
                if (genStatDuration) genStatDuration.textContent = `${meta.duration_sec || 0}s`;
                if (genStatSeed) genStatSeed.textContent = meta.seed || 'Ngẫu nhiên';
                if (genAuditPromptEn) genAuditPromptEn.textContent = meta.final_positive || meta.translated_prompt || 'N/A';

                if (btnDownloadGenPng) {
                    btnDownloadGenPng.href = currentGenResult.download_url;
                    btnDownloadGenPng.download = `ClarityAI_${currentGenResult.filename}`;
                }
                if (btnDownloadGenJpg) {
                    btnDownloadGenJpg.href = currentGenResult.download_jpg_url;
                    btnDownloadGenJpg.download = `ClarityAI_${currentGenResult.filename.replace('.png', '.jpg')}`;
                }

                // Show Result Container
                if (genProcessingState) genProcessingState.classList.add('hidden');
                if (genResultContainer) genResultContainer.classList.remove('hidden');

                // Refresh history drawer
                fetchHistory();
                if (typeof loadVaultItems === "function") loadVaultItems(1);

                showToast(`✨ Tạo ảnh thành công trong ${meta.duration_sec}s trên GPU RTX 3060!`);

            } catch (err) {
                console.error(err);
                showToast(`Lỗi tạo ảnh: ${err.message}`, 'error');
                if (genProcessingState) genProcessingState.classList.add('hidden');
                if (genEmptyState) genEmptyState.classList.remove('hidden');
            } finally {
                isGenProcessing = false;
                btnGenerate.disabled = false;
                if (genSpinner) genSpinner.classList.add('hidden');
                if (genBtnIcon) genBtnIcon.classList.remove('hidden');
                if (btnGenerateText) {
                    btnGenerateText.textContent = currentGenMode === 'i2i'
                        ? 'BẮT ĐẦU BIẾN ĐỔI ẢNH (I2I · GPU RTX 3060)'
                        : 'BẮT ĐẦU TẠO ẢNH AI (T2I · GPU RTX 3060)';
                }
                if (genTimerInterval) clearInterval(genTimerInterval);
            }
        });
    }

    // 5. Workflow Inter-tab Integration
    // Save to Downloads directly
    if (btnSaveGenToDownloads) {
        btnSaveGenToDownloads.addEventListener('click', async () => {
            if (!currentGenResult?.filename) return;
            showToast(`Đang lưu ảnh ${currentGenResult.filename} vào Downloads...`);
            try {
                const formData = new FormData();
                formData.append('filename', currentGenResult.filename);
                const res = await fetch('/api/save-to-downloads', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã lưu trực tiếp vào Downloads: ${data.filename}`);
                } else {
                    throw new Error(data.message);
                }
            } catch (err) {
                showToast(`Lỗi: ${err.message}`, 'error');
            }
        });
    }

    // Send to Enhancer (Upscale 2x/4x)
    if (btnSendToEnhancer) {
        btnSendToEnhancer.addEventListener('click', () => {
            if (!currentGenResult?.filename) return;

            // Switch to Enhancer Tab
            switchAppTab('enhancer');

            // Load generated image into Enhancer Preview
            currentFile = null;
            currentSampleId = null;

            if (uploadThumb) uploadThumb.src = currentGenResult.result_url;
            if (previewFileName) previewFileName.textContent = currentGenResult.filename;
            if (previewFileDims) previewFileDims.textContent = `${currentGenResult.meta?.width || 512} x ${currentGenResult.meta?.height || 512} · ${currentGenResult.file_sizes?.result_kb || 0} KB`;

            if (dropPrompt) dropPrompt.classList.add('hidden');
            if (uploadPreviewWrapper) uploadPreviewWrapper.classList.remove('hidden');

            showToast('🔍 Đã chuyển ảnh sang Siêu Làm Nét! Chọn mức 2x hoặc 4x và bấm "Bắt Đầu Làm Nét".');
        });
    }

    // Send to Aspect Converter
    if (btnSendToAspect) {
        btnSendToAspect.addEventListener('click', () => {
            if (!currentGenResult?.filename) return;

            // Switch to Aspect Tab
            switchAppTab('aspect');

            // Set up aspect source
            currentAspectSourceFilename = currentGenResult.filename;
            currentAspectFile = null;
            currentAspectSampleId = null;

            if (aspectThumb) aspectThumb.src = currentGenResult.result_url;
            if (aspectFileName) aspectFileName.textContent = currentGenResult.filename;
            if (aspectFileDims) aspectFileDims.textContent = `${currentGenResult.meta?.width || 512} x ${currentGenResult.meta?.height || 512} · ${currentGenResult.file_sizes?.result_kb || 0} KB`;

            if (aspectDropPrompt) aspectDropPrompt.classList.add('hidden');
            if (aspectPreviewWrapper) aspectPreviewWrapper.classList.remove('hidden');

            showToast('📐 Đã chuyển ảnh sang Đổi Tỷ Lệ! Chọn tỷ lệ 9:16 hoặc 16:9 và bấm chuyển đổi.');
        });
    }

    // Send to Compressor
    if (btnSendToCompressor) {
        btnSendToCompressor.addEventListener('click', () => {
            if (!currentGenResult?.filename) return;
            switchAppTab('compress');
            showToast('🗜️ Đã chuyển sang Nén Dung Lượng!');
        });
    }

    // Use for next I2I iteration
    if (btnUseForNextI2i) {
        btnUseForNextI2i.addEventListener('click', () => {
            if (!currentGenResult?.filename) return;

            setGenMode('i2i');
            currentGenSourceFilename = currentGenResult.filename;
            currentGenFile = null;
            currentGenSampleId = null;

            if (genThumb) genThumb.src = currentGenResult.result_url;
            if (genFileName) genFileName.textContent = currentGenResult.filename;
            if (genFileDims) genFileDims.textContent = `${currentGenResult.meta?.width || 512} x ${currentGenResult.meta?.height || 512} · ${currentGenResult.file_sizes?.result_kb || 0} KB`;

            if (genDropPrompt) genDropPrompt.classList.add('hidden');
            if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.remove('hidden');

            showToast('🔄 Đã nạp ảnh làm nguồn cho vòng sáng tạo Image-to-Image tiếp theo!');
        });
    }

    // Clipboard paste (Ctrl + V) when on Generator tab
    window.addEventListener('paste', (e) => {
        if (!viewGenerator || viewGenerator.classList.contains('hidden')) return;
        if (currentGenMode !== 'i2i') return;

        const items = e.clipboardData?.items;
        if (!items) return;

        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                const file = items[i].getAsFile();
                if (file) {
                    handleGenFileSelect(file);
                    showToast('📋 Đã dán ảnh từ Clipboard vào Image-to-Image!');
                    break;
                }
            }
        }
    });

    // 
    // ========================================================================
    // ========================================================================
    // 11.5. PROMPT VAULT & DATA ENGINEERING STUDIO
    // ========================================================================
    const genVaultCard = document.getElementById('genVaultCard');
    const btnVaultRefresh = document.getElementById('btnVaultRefresh');
    const vaultSearchInput = document.getElementById('vaultSearchInput');
    const btnClearVaultSearch = document.getElementById('btnClearVaultSearch');
    const vaultFilterBtns = document.querySelectorAll('.vault-filter-btn');
    const vaultLoading = document.getElementById('vaultLoading');
    const vaultEmptyState = document.getElementById('vaultEmptyState');
    const vaultItemsGrid = document.getElementById('vaultItemsGrid');
    const btnVaultPrevPage = document.getElementById('btnVaultPrevPage');
    const btnVaultNextPage = document.getElementById('btnVaultNextPage');
    const vaultPageInfo = document.getElementById('vaultPageInfo');
    const vaultCountAll = document.getElementById('vaultCountAll');
    const btnSearchModeFts = document.getElementById('btnSearchModeFts');
    const btnSearchModeSemantic = document.getElementById('btnSearchModeSemantic');

    // Data Studio Modal Elements
    const btnOpenDataStudio = document.getElementById('btnOpenDataStudio');
    const dataStudioModal = document.getElementById('dataStudioModal');
    const btnCloseDataStudio = document.getElementById('btnCloseDataStudio');
    const studioTabBtns = document.querySelectorAll('.studio-tab-btn');
    const paneObservability = document.getElementById('paneObservability');
    const paneStorage = document.getElementById('paneStorage');
    const paneExport = document.getElementById('paneExport');

    // Maintenance Action Buttons
    const btnRunCleanTemp = document.getElementById('btnRunCleanTemp');
    const btnRunOptimizeDb = document.getElementById('btnRunOptimizeDb');
    const btnRunRebuildThumbs = document.getElementById('btnRunRebuildThumbs');

    let vaultCurrentPage = 1;
    let vaultPageSize = 12;
    let vaultSearchQuery = '';
    let vaultSearchMode = 'fts'; // 'fts' or 'semantic'
    let vaultFilterMode = 'all';
    let vaultFilterFav = false;
    let vaultTotalPages = 1;
    let vaultIsLoading = false;
    let vaultSearchDebounce = null;

    async function loadVaultItems(page = 1) {
        if (vaultIsLoading) return;
        vaultIsLoading = true;
        vaultCurrentPage = page;

        if (vaultLoading) vaultLoading.classList.remove('hidden');
        if (vaultEmptyState) vaultEmptyState.classList.add('hidden');
        if (vaultItemsGrid) vaultItemsGrid.innerHTML = '';

        try {
            let data;
            if (vaultSearchMode === 'semantic' && vaultSearchQuery.trim()) {
                // Semantic Search with CLIP ViT
                const params = new URLSearchParams({
                    query: vaultSearchQuery.trim(),
                    top_k: '24',
                    mode: vaultFilterMode,
                    min_similarity: '0.12'
                });
                const res = await fetch(`/api/vault/semantic-search?${params.toString()}`);
                data = await res.json();
            } else {
                // Relational / FTS5 Full-Text Search
                const params = new URLSearchParams({
                    page: vaultCurrentPage,
                    page_size: vaultPageSize,
                    search: vaultSearchQuery,
                    mode: vaultFilterMode,
                    favorites_only: vaultFilterFav ? 'true' : 'false'
                });
                const res = await fetch(`/api/vault/images?${params.toString()}`);
                data = await res.json();
            }

            if (data.status !== 'success') {
                throw new Error(data.message || 'Lỗi truy vấn kho dữ liệu');
            }

            const { items, total, total_pages, is_semantic } = data.data;
            vaultTotalPages = total_pages || 1;

            if (vaultCountAll && vaultFilterMode === 'all' && !vaultSearchQuery && !vaultFilterFav) {
                vaultCountAll.textContent = total;
            }

            if (!items || items.length === 0) {
                if (vaultEmptyState) {
                    vaultEmptyState.classList.remove('hidden');
                    const p = vaultEmptyState.querySelector('p');
                    if (p) p.textContent = vaultSearchMode === 'semantic'
                        ? 'Không tìm thấy tác phẩm nào khớp với ngữ nghĩa mô tả AI.'
                        : 'Chưa có tác phẩm nào phù hợp trong kho lưu trữ.';
                }
            } else {
                renderVaultCards(items, is_semantic);
            }

            // Pagination update
            if (vaultPageInfo) {
                vaultPageInfo.textContent = is_semantic
                    ? `Kết quả Semantic CLIP: ${items.length} tác phẩm tương đồng cao nhất`
                    : `Trang ${vaultCurrentPage} / ${vaultTotalPages} (${total} tác phẩm)`;
            }
            if (btnVaultPrevPage) btnVaultPrevPage.disabled = is_semantic || vaultCurrentPage <= 1;
            if (btnVaultNextPage) btnVaultNextPage.disabled = is_semantic || vaultCurrentPage >= vaultTotalPages;

        } catch (err) {
            console.error('[PromptVault] Error loading items:', err);
            if (vaultEmptyState) {
                vaultEmptyState.classList.remove('hidden');
                const p = vaultEmptyState.querySelector('p');
                if (p) p.textContent = `Lỗi tải kho lưu trữ: ${err.message}`;
            }
        } finally {
            vaultIsLoading = false;
            if (vaultLoading) vaultLoading.classList.add('hidden');
        }
    }

    function renderVaultCards(items, isSemantic = false) {
        if (!vaultItemsGrid) return;
        vaultItemsGrid.innerHTML = '';

        items.forEach(item => {
            const card = document.createElement('div');
            card.className = 'vault-item-card';
            card.dataset.id = item.id;

            const modeClass = (item.mode || 't2i').toLowerCase();
            const isFav = item.is_favorite === 1;
            const thumbUrl = item.thumbnail_url || item.image_url;
            const fullUrl = item.image_url;
            const displayPrompt = item.prompt || item.final_positive || 'Không có mô tả';

            const esc = (str) => {
                if (!str) return '';
                return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
            };

            const semanticTagHtml = (isSemantic && item.match_percent)
                ? `<span class="vault-tag" style="background: rgba(236, 72, 153, 0.2); color: #f472b6; border-color: rgba(236, 72, 153, 0.4);"><i class="fa-solid fa-bullseye"></i> ${item.match_percent}% Khớp AI</span>`
                : '';

            card.innerHTML = `
                <div class="vault-thumb-wrap">
                    <img src="${thumbUrl}" alt="${esc(displayPrompt)}" class="vault-thumb-img" loading="lazy" title="Click để xem chi tiết tác phẩm">
                    <span class="vault-badge-mode ${modeClass}">${modeClass.toUpperCase()}</span>
                    <button type="button" class="vault-btn-fav ${isFav ? 'active' : ''}" data-id="${item.id}" title="${isFav ? 'Bỏ yêu thích' : 'Đánh dấu yêu thích'}">
                        <i class="fa-solid fa-star"></i>
                    </button>
                    <a href="${item.download_url || fullUrl}" download class="vault-btn-download" title="Tải file PNG gốc">
                        <i class="fa-solid fa-download"></i>
                    </a>
                </div>
                <div class="vault-item-body">
                    <div class="vault-prompt-preview" title="${esc(displayPrompt)}">
                        ${esc(displayPrompt)}
                    </div>
                    <div class="vault-meta-tags">
                        ${semanticTagHtml}
                        ${item.style_preset && item.style_preset !== 'auto' ? `<span class="vault-tag"><i class="fa-solid fa-palette text-cyan"></i> ${esc(item.style_preset)}</span>` : ''}
                        <span class="vault-tag"><i class="fa-solid fa-expand"></i> ${esc(item.aspect_ratio || '1:1')}</span>
                        ${item.seed && item.seed !== -1 ? `<span class="vault-tag seed-tag"><i class="fa-solid fa-fingerprint"></i> ${item.seed}</span>` : ''}
                    </div>
                    <div class="vault-footer-info">
                        <span><i class="fa-regular fa-clock"></i> ${esc(item.created_at ? item.created_at.substring(0, 16) : '')}</span>
                        <span>${item.file_size_kb || 0} KB</span>
                    </div>
                </div>
                <div class="vault-item-actions">
                    <button type="button" class="btn-vault-reuse" title="Nạp toàn bộ prompt, phong cách & thông số để tạo lại">
                        <i class="fa-solid fa-wand-magic-sparkles"></i> Tái Sử Dụng Prompt
                    </button>
                    <button type="button" class="btn-vault-icon-action btn-copy-prompt" title="Sao chép Prompt">
                        <i class="fa-regular fa-copy"></i>
                    </button>
                    <button type="button" class="btn-vault-icon-action btn-vault-delete" title="Xóa tác phẩm">
                        <i class="fa-regular fa-trash-can"></i>
                    </button>
                </div>
            `;

            // Click thumbnail -> view preview
            const thumbImg = card.querySelector('.vault-thumb-img');
            thumbImg.addEventListener('click', () => {
                if (genResultImg && genResultContainer) {
                    genResultImg.src = fullUrl;
                    if (genStatResolution) genStatResolution.textContent = `${item.width || 512} x ${item.height || 512}`;
                    if (genStatFilesize) genStatFilesize.textContent = `${item.file_size_kb || 0} KB`;
                    if (genStatDuration) genStatDuration.textContent = `${item.duration_sec || 0}s`;
                    if (genStatSeed) genStatSeed.textContent = item.seed || 'Ngẫu nhiên';
                    if (genAuditPromptEn) genAuditPromptEn.textContent = item.final_positive || item.translated_prompt || item.prompt;
                    if (btnDownloadGenPng) {
                        btnDownloadGenPng.href = item.download_url || fullUrl;
                        btnDownloadGenPng.download = `ClarityAI_${item.filename}`;
                    }
                    if (btnDownloadGenJpg) {
                        btnDownloadGenJpg.href = item.download_jpg_url || fullUrl;
                    }
                    if (genEmptyState) genEmptyState.classList.add('hidden');
                    if (genProcessingState) genProcessingState.classList.add('hidden');
                    genResultContainer.classList.remove('hidden');
                    genResultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    showToast(`🔍 Đang hiển thị chi tiết tác phẩm #${item.id}`);
                }
            });

            // Toggle favorite
            const favBtn = card.querySelector('.vault-btn-fav');
            favBtn.addEventListener('click', async (e) => {
                e.stopPropagation();
                try {
                    const res = await fetch('/api/vault/toggle-favorite', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ id: item.id })
                    });
                    const d = await res.json();
                    if (d.status === 'success') {
                        item.is_favorite = d.data.is_favorite;
                        favBtn.classList.toggle('active', item.is_favorite === 1);
                        favBtn.title = item.is_favorite === 1 ? 'Bỏ yêu thích' : 'Đánh dấu yêu thích';
                        showToast(item.is_favorite === 1 ? '⭐ Đã thêm vào mục Yêu thích!' : 'Đã bỏ yêu thích.');
                    }
                } catch (err) {
                    showToast('Lỗi cập nhật yêu thích', 'error');
                }
            });

            // Reuse prompt button
            const reuseBtn = card.querySelector('.btn-vault-reuse');
            reuseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                applyPromptReuse(item);
            });

            // Copy prompt button
            const copyBtn = card.querySelector('.btn-copy-prompt');
            copyBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                if (navigator.clipboard && item.prompt) {
                    navigator.clipboard.writeText(item.prompt).then(() => {
                        showToast('📋 Đã sao chép Prompt vào clipboard!');
                    });
                }
            });

            // Delete button
            const delBtn = card.querySelector('.btn-vault-delete');
            delBtn.addEventListener('click', async (e) => {
                e.stopPropagation();
                if (!confirm(`Bạn có chắc chắn muốn xóa tác phẩm này khỏi kho lưu trữ?`)) return;
                try {
                    const res = await fetch(`/api/vault/images/${item.id}`, { method: 'DELETE' });
                    const d = await res.json();
                    if (d.status === 'success') {
                        showToast('🗑️ Đã xóa tác phẩm khỏi kho lưu trữ.');
                        card.remove();
                        if (vaultItemsGrid.children.length === 0) {
                            loadVaultItems(vaultCurrentPage);
                        }
                    } else {
                        throw new Error(d.message);
                    }
                } catch (err) {
                    showToast(`Lỗi xóa: ${err.message}`, 'error');
                }
            });

            vaultItemsGrid.appendChild(card);
        });
    }

    function applyPromptReuse(item) {
        if (typeof switchAppTab === 'function') {
            switchAppTab('generator');
        } else if (tabBtnGenerator) {
            tabBtnGenerator.click();
        }

        const mode = (item.mode || 't2i').toLowerCase();
        if (typeof setGenMode === 'function') {
            setGenMode(mode);
        }

        if (genPrompt) {
            genPrompt.value = item.prompt || '';
        }

        if (genStylePreset && item.style_preset) {
            genStylePreset.value = item.style_preset;
        }

        if (genModelSelect && item.model_id) {
            if (genModelsMap[item.model_id] || Array.from(genModelSelect.options).some(o => o.value === item.model_id)) {
                genModelSelect.value = item.model_id;
            }
            syncGeneratorParamsForModel(genModelSelect.value, false);
        }

        if (item.aspect_ratio) {
            selectAspectRatio(item.aspect_ratio);
        }

        if (genSeed) {
            genSeed.value = (item.seed !== undefined && item.seed !== -1 && item.seed !== null) ? item.seed : '';
        }
        if (genSteps && item.steps) {
            if (Number(item.steps) < Number(genSteps.min)) genSteps.min = item.steps;
            genSteps.value = item.steps;
            if (genStepsVal) genStepsVal.textContent = item.steps;
        }
        if (genCfg && item.cfg_scale) {
            genCfg.value = item.cfg_scale;
            if (genCfgVal) genCfgVal.textContent = parseFloat(item.cfg_scale).toFixed(1);
        }
        if (genStrength && item.strength) {
            genStrength.value = item.strength;
            updateStrengthHint(item.strength);
        }

        if (genNegativePrompt && item.negative_prompt) {
            genNegativePrompt.value = item.negative_prompt;
        }

        if (mode === 'i2i' && item.image_url) {
            currentGenSourceFilename = item.filename;
            currentGenFile = null;
            currentGenSampleId = null;
            if (genThumb) genThumb.src = item.thumbnail_url || item.image_url;
            if (genFileName) genFileName.textContent = item.filename;
            if (genFileDims) genFileDims.textContent = `${item.width || 512} x ${item.height || 512}`;
            if (genDropPrompt) genDropPrompt.classList.add('hidden');
            if (genUploadPreviewWrapper) genUploadPreviewWrapper.classList.remove('hidden');
        }

        if (genPrompt) {
            genPrompt.scrollIntoView({ behavior: 'smooth', block: 'center' });
            genPrompt.classList.remove('flash-highlight');
            void genPrompt.offsetWidth;
            genPrompt.classList.add('flash-highlight');
            setTimeout(() => genPrompt.focus(), 350);
        }

        showToast(`✨ Đã nạp lại Prompt & Cài đặt từ tác phẩm #${item.id}! Sẵn sàng tạo tác phẩm mới.`);
    }

    // Search Mode Toggle (FTS5 Keyword vs CLIP Semantic)
    if (btnSearchModeFts && btnSearchModeSemantic) {
        btnSearchModeFts.addEventListener('click', () => {
            vaultSearchMode = 'fts';
            btnSearchModeFts.classList.add('active');
            btnSearchModeSemantic.classList.remove('active');
            if (vaultSearchInput) vaultSearchInput.placeholder = 'Tìm từ khóa Prompt tiếng Việt/Anh, Model, Seed...';
            loadVaultItems(1);
        });

        btnSearchModeSemantic.addEventListener('click', () => {
            vaultSearchMode = 'semantic';
            btnSearchModeSemantic.classList.add('active');
            btnSearchModeFts.classList.remove('active');
            if (vaultSearchInput) vaultSearchInput.placeholder = '🧠 Nhập mô tả ngữ nghĩa (Ví dụ: hoàng hôn tím, phong cảnh viễn tưởng, mèo dễ thương)...';
            showToast('🧠 Đã bật chế độ Tìm Kiếm Ngữ Nghĩa CLIP ViT!');
            if (vaultSearchQuery) loadVaultItems(1);
        });
    }

    // Vault Event Listeners
    if (btnVaultRefresh) {
        btnVaultRefresh.addEventListener('click', () => {
            showToast('🔄 Đang đồng bộ kho dữ liệu...');
            loadVaultItems(vaultCurrentPage);
        });
    }

    if (vaultSearchInput) {
        vaultSearchInput.addEventListener('input', (e) => {
            vaultSearchQuery = e.target.value.trim();
            if (btnClearVaultSearch) {
                btnClearVaultSearch.classList.toggle('hidden', !vaultSearchQuery);
            }
            if (vaultSearchDebounce) clearTimeout(vaultSearchDebounce);
            vaultSearchDebounce = setTimeout(() => {
                loadVaultItems(1);
            }, 350);
        });
    }

    if (btnClearVaultSearch) {
        btnClearVaultSearch.addEventListener('click', () => {
            if (vaultSearchInput) vaultSearchInput.value = '';
            vaultSearchQuery = '';
            btnClearVaultSearch.classList.add('hidden');
            loadVaultItems(1);
        });
    }

    vaultFilterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            vaultFilterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            if (btn.dataset.filterFav === 'true') {
                vaultFilterFav = true;
                vaultFilterMode = 'all';
            } else {
                vaultFilterFav = false;
                vaultFilterMode = btn.dataset.filterMode || 'all';
            }
            loadVaultItems(1);
        });
    });

    if (btnVaultPrevPage) {
        btnVaultPrevPage.addEventListener('click', () => {
            if (vaultCurrentPage > 1) loadVaultItems(vaultCurrentPage - 1);
        });
    }

    if (btnVaultNextPage) {
        btnVaultNextPage.addEventListener('click', () => {
            if (vaultCurrentPage < vaultTotalPages) loadVaultItems(vaultCurrentPage + 1);
        });
    }

    // ========================================================================
    // DATA STUDIO MODAL LOGIC & MAINTENANCE ACTIONS
    // ========================================================================
    async function loadStudioAnalytics() {
        try {
            const res = await fetch('/api/vault/analytics');
            const d = await res.json();
            if (d.status === 'success') {
                const s = d.data;
                const mTotal = document.getElementById('metricTotalImages');
                const mStorage = document.getElementById('metricTotalStorage');
                const mLatency = document.getElementById('metricLatency');
                const mFav = document.getElementById('metricFavorites');
                const mRatio = document.getElementById('metricModeRatio');
                const mFavRatio = document.getElementById('metricFavRatio');

                if (mTotal) mTotal.textContent = s.total_generated;
                if (mStorage) mStorage.textContent = `${s.total_storage_mb} MB`;
                if (mLatency) mLatency.textContent = `${s.latency.p50_sec}s / ${s.latency.p95_sec}s`;
                if (mFav) mFav.textContent = s.total_favorites;
                if (mRatio) mRatio.textContent = `T2I: ${s.total_t2i} · I2I: ${s.total_i2i}`;
                if (mFavRatio) {
                    const pct = s.total_generated > 0 ? Math.round((s.total_favorites / s.total_generated) * 100) : 0;
                    mFavRatio.textContent = `Tỷ lệ yêu thích: ${pct}%`;
                }

                // Render Top Styles
                const stylesList = document.getElementById('distStylesList');
                if (stylesList && s.top_styles) {
                    stylesList.innerHTML = '<span class="studio-section-title" style="margin-bottom: 6px; font-size: 0.82rem;">Phong cách hàng đầu:</span>';
                    s.top_styles.forEach(st => {
                        const pill = document.createElement('div');
                        pill.className = 'dist-item-pill';
                        pill.innerHTML = `<span><i class="fa-solid fa-paintbrush text-cyan"></i> ${st.style || 'Tự do'}</span><span class="count-badge">${st.count} ảnh</span>`;
                        stylesList.appendChild(pill);
                    });
                }

                // Render Aspect Ratios
                const aspectList = document.getElementById('distAspectList');
                if (aspectList && s.aspect_ratios) {
                    aspectList.innerHTML = '<span class="studio-section-title" style="margin-bottom: 6px; font-size: 0.82rem;">Tỷ lệ khung hình:</span>';
                    s.aspect_ratios.forEach(ar => {
                        const pill = document.createElement('div');
                        pill.className = 'dist-item-pill';
                        pill.innerHTML = `<span><i class="fa-solid fa-expand text-purple"></i> ${ar.ratio || '1:1'}</span><span class="count-badge">${ar.count} ảnh</span>`;
                        aspectList.appendChild(pill);
                    });
                }
            }
        } catch (e) {
            console.warn('[DataStudio] Analytics load failed:', e);
        }
    }

    async function loadStudioStorage() {
        try {
            const res = await fetch('/api/vault/storage');
            const d = await res.json();
            if (d.status === 'success') {
                const s = d.data;
                const oVal = document.getElementById('storageOutputsVal');
                const tVal = document.getElementById('storageThumbnailsVal');
                const uVal = document.getElementById('storageUploadsVal');
                const dbVal = document.getElementById('storageDbVal');

                if (oVal) oVal.textContent = `${s.outputs.size_mb} MB (${s.outputs.file_count} tệp)`;
                if (tVal) tVal.textContent = `${s.thumbnails.size_mb} MB (${s.thumbnails.file_count} thumbnails)`;
                if (uVal) uVal.textContent = `${s.uploads.size_mb} MB (${s.uploads.file_count} tệp tạm)`;
                if (dbVal) dbVal.textContent = `${s.database.size_kb} KB (${s.database.wal_active ? 'WAL Active' : 'Standard'})`;
            }
        } catch (e) {
            console.warn('[DataStudio] Storage load failed:', e);
        }
    }

    if (btnOpenDataStudio && dataStudioModal) {
        btnOpenDataStudio.addEventListener('click', () => {
            dataStudioModal.classList.remove('hidden');
            loadStudioAnalytics();
            loadStudioStorage();
        });
    }

    if (btnCloseDataStudio && dataStudioModal) {
        btnCloseDataStudio.addEventListener('click', () => {
            dataStudioModal.classList.add('hidden');
        });
    }

    if (dataStudioModal) {
        dataStudioModal.addEventListener('click', (e) => {
            if (e.target === dataStudioModal) {
                dataStudioModal.classList.add('hidden');
            }
        });
    }

    studioTabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            studioTabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const target = btn.dataset.studioTab;

            if (paneObservability) paneObservability.classList.toggle('hidden', target !== 'observability');
            if (paneStorage) paneStorage.classList.toggle('hidden', target !== 'storage');
            if (paneExport) paneExport.classList.toggle('hidden', target !== 'export');

            if (target === 'observability') loadStudioAnalytics();
            if (target === 'storage') loadStudioStorage();
        });
    });

    // Maintenance Handlers
    if (btnRunCleanTemp) {
        btnRunCleanTemp.addEventListener('click', async () => {
            btnRunCleanTemp.disabled = true;
            btnRunCleanTemp.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang dọn dẹp...';
            try {
                const res = await fetch('/api/vault/clean-temp', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ max_age_hours: 24 })
                });
                const d = await res.json();
                if (d.status === 'success') {
                    showToast(`🧹 Đã dọn dẹp ${d.data.cleaned_count} tệp tạm, giải phóng ${d.data.freed_mb} MB đĩa!`);
                    loadStudioStorage();
                }
            } catch (e) {
                showToast(`Lỗi dọn dẹp: ${e.message}`, 'error');
            } finally {
                btnRunCleanTemp.disabled = false;
                btnRunCleanTemp.innerHTML = '<i class="fa-solid fa-trash-can"></i> Dọn Dẹp File Tạm';
            }
        });
    }

    if (btnRunOptimizeDb) {
        btnRunOptimizeDb.addEventListener('click', async () => {
            btnRunOptimizeDb.disabled = true;
            btnRunOptimizeDb.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang nén DB...';
            try {
                const res = await fetch('/api/vault/optimize-db', { method: 'POST' });
                const d = await res.json();
                if (d.status === 'success') {
                    showToast(`🚀 Đã tối ưu hóa và nén SQLite DB (${d.data.db_size_kb} KB) trong ${d.data.duration_sec}s!`);
                    loadStudioStorage();
                }
            } catch (e) {
                showToast(`Lỗi nén DB: ${e.message}`, 'error');
            } finally {
                btnRunOptimizeDb.disabled = false;
                btnRunOptimizeDb.innerHTML = '<i class="fa-solid fa-compact-disc"></i> Nén & Tối Ưu DB';
            }
        });
    }

    if (btnRunRebuildThumbs) {
        btnRunRebuildThumbs.addEventListener('click', async () => {
            btnRunRebuildThumbs.disabled = true;
            btnRunRebuildThumbs.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang đồng bộ...';
            try {
                const res = await fetch('/api/vault/rebuild-thumbnails', { method: 'POST' });
                const d = await res.json();
                if (d.status === 'success') {
                    showToast(`🖼️ Đã kiểm tra và đồng bộ ${d.rebuilt_count} ảnh thumbnail WebP!`);
                    loadStudioStorage();
                }
            } catch (e) {
                showToast(`Lỗi đồng bộ: ${e.message}`, 'error');
            } finally {
                btnRunRebuildThumbs.disabled = false;
                btnRunRebuildThumbs.innerHTML = '<i class="fa-solid fa-arrows-rotate"></i> Đồng Bộ Thumbnails';
            }
        });
    }

    // Auto load vault when switching to generator tab
    if (tabBtnGenerator) {
        tabBtnGenerator.addEventListener('click', () => {
            if (vaultItemsGrid && vaultItemsGrid.children.length === 0) {
                loadVaultItems(1);
            }
        });
    }

    // Initial load of Vault
    setTimeout(() => {
        loadVaultItems(1);
    }, 800);

    // // 12. INLINE AI PROMPT OPTIMIZER (GENERATOR STUDIO)
    // ========================================================================
    const optNaturalInput = document.getElementById('optNaturalInput');
    const btnRunPromptOpt = document.getElementById('btnRunPromptOpt');
    const aiOptResultPreview = document.getElementById('aiOptResultPreview');
    const aiOptStyleTag = document.getElementById('aiOptStyleTag');
    const aiOptPreviewText = document.getElementById('aiOptPreviewText');
    const btnApplyOptimizedPrompt = document.getElementById('btnApplyOptimizedPrompt');

    let currentOptimizedPromptData = null;

    if (btnRunPromptOpt && optNaturalInput) {
        btnRunPromptOpt.addEventListener('click', runInlinePromptOptimizer);
        optNaturalInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                runInlinePromptOptimizer();
            }
        });
    }

    async function runInlinePromptOptimizer() {
        const text = optNaturalInput.value.trim();
        if (!text) {
            showToast('Vui lòng nhập ý tưởng hoặc câu mô tả tự nhiên!', 'error');
            optNaturalInput.focus();
            return;
        }

        const originalBtnHtml = btnRunPromptOpt.innerHTML;
        btnRunPromptOpt.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang tối ưu...';
        btnRunPromptOpt.disabled = true;

        try {
            const currentStyle = genStylePreset ? genStylePreset.value : 'auto';
            const res = await fetch('/api/llm/optimize-prompt', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: text,
                    style_preset: currentStyle
                })
            });

            const data = await res.json();
            if (data.status === 'success' && data.data) {
                currentOptimizedPromptData = data.data;
                aiOptPreviewText.textContent = data.data.optimized_prompt;
                aiOptStyleTag.textContent = data.data.style_preset ? `Phong cách: ${data.data.style_preset}` : 'Điện ảnh 8K';
                aiOptResultPreview.classList.remove('hidden');
                showToast(`⚡ AI đã tối ưu Prompt xong trong ${data.data.duration_sec || 0.05}s!`);
            } else {
                throw new Error(data.message || 'Lỗi khi tối ưu prompt');
            }
        } catch (err) {
            console.error('Prompt Optimizer Error:', err);
            showToast(`Lỗi: ${err.message}`, 'error');
        } finally {
            btnRunPromptOpt.innerHTML = originalBtnHtml;
            btnRunPromptOpt.disabled = false;
        }
    }

    if (btnApplyOptimizedPrompt) {
        btnApplyOptimizedPrompt.addEventListener('click', () => {
            if (!currentOptimizedPromptData) return;

            if (genPrompt) {
                genPrompt.value = currentOptimizedPromptData.optimized_prompt;
                genPrompt.focus();
            }
            if (genNegativePrompt && currentOptimizedPromptData.negative_prompt) {
                genNegativePrompt.value = currentOptimizedPromptData.negative_prompt;
            }
            if (genStylePreset && currentOptimizedPromptData.style_preset) {
                genStylePreset.value = currentOptimizedPromptData.style_preset;
            }

            aiOptResultPreview.classList.add('hidden');
            showToast('✅ Đã nạp Prompt chuẩn 8K & Negative Prompt vào Studio Tạo Ảnh!');
        });
    }

    // ========================================================================
    // 13. TRỢ LÝ AI & CHATBOT CONSULTANT (VIEW 6)
    // ========================================================================
    const chatMessagesContainer = document.getElementById('chatMessagesContainer');
    const chatInputText = document.getElementById('chatInputText');
    const btnSendChatMessage = document.getElementById('btnSendChatMessage');
    const chatFileInput = document.getElementById('chatFileInput');
    const btnAttachChatImage = document.getElementById('btnAttachChatImage');
    const chatAttachedImageBar = document.getElementById('chatAttachedImageBar');
    const chatAttachedThumb = document.getElementById('chatAttachedThumb');
    const chatAttachedName = document.getElementById('chatAttachedName');
    const chatAttachedSize = document.getElementById('chatAttachedSize');
    const btnRemoveAttachedImg = document.getElementById('btnRemoveAttachedImg');
    const chatDropTarget = document.getElementById('chatDropTarget');
    const btnClearChatHistory = document.getElementById('btnClearChatHistory');

    // LLM Provider Hub DOM
    const llmProviderSelect = document.getElementById('llmProviderSelect');
    const llmStatusDot = document.getElementById('llmStatusDot');
    const llmStatusTitle = document.getElementById('llmStatusTitle');
    const llmProviderDesc = document.getElementById('llmProviderDesc');
    const llmExternalConfig = document.getElementById('llmExternalConfig');
    const llmModelSelect = document.getElementById('llmModelSelect');
    const btnTestLLMConnection = document.getElementById('btnTestLLMConnection');
    const llmPingResult = document.getElementById('llmPingResult');
    const chatActiveEngineText = document.getElementById('chatActiveEngineText');

    let currentChatAttachedFile = null;
    let chatConversationHistory = [];
    let isChatProcessing = false;

    // Fetch LLM Status on Load
    fetchLLMProvidersStatus();

    async function fetchLLMProvidersStatus() {
        try {
            const res = await fetch('/api/llm/status');
            const data = await res.json();
            if (data.status === 'success' && data.data) {
                renderLLMStatus(data.data);
            }
        } catch (e) {
            console.warn('LLM Status check failed', e);
        }
    }

    function renderLLMStatus(statusData) {
        const activeProv = statusData.active_provider || 'built_in';
        if (llmProviderSelect) llmProviderSelect.value = activeProv;

        const provInfo = statusData.providers?.[activeProv];
        const isOnline = provInfo?.available !== false;

        // Update dot
        if (llmStatusDot) {
            llmStatusDot.className = isOnline ? 'pulse-indicator-green' : 'pulse-indicator-red';
        }

        // Update badge
        const badgeEl = document.querySelector('.badge-free');
        if (badgeEl) {
            badgeEl.textContent = provInfo?.badge || (isOnline ? 'SẴN SÀNG' : 'CHƯA BẬT');
            badgeEl.className = isOnline ? 'badge-free' : 'badge-free badge-offline';
        }

        // Update chat header online dot & subtitle
        const chatOnlineDot = document.querySelector('.chat-online-dot');
        if (chatOnlineDot) {
            chatOnlineDot.className = isOnline ? 'chat-online-dot' : 'chat-online-dot offline';
        }

        if (activeProv === 'built_in') {
            if (llmStatusTitle) llmStatusTitle.textContent = '⚡ Clarity Local Hybrid Engine';
            if (llmProviderDesc) llmProviderDesc.textContent = 'Mô hình chuyên gia cục bộ tích hợp sẵn, phản hồi tức thì 0.05s, 100% Free.';
            if (chatActiveEngineText) chatActiveEngineText.textContent = 'Clarity AI Hybrid Engine (Local & Sẵn sàng)';
            if (llmExternalConfig) llmExternalConfig.classList.add('hidden');
        } else if (activeProv === 'local_qwen') {
            if (llmStatusTitle) llmStatusTitle.textContent = '🤖 Qwen 2.5 Instruct Local GPU';
            if (llmProviderDesc) llmProviderDesc.textContent = 'Mô hình ngôn ngữ lớn Qwen 2.5 Instruct chạy trực tiếp trên GPU RTX 3060 của máy, hiểu tiếng Việt và tối ưu prompt sáng tạo xuất sắc.';
            if (chatActiveEngineText) chatActiveEngineText.textContent = 'Qwen 2.5 Instruct (Local RTX 3060 CUDA)';
            if (llmExternalConfig) llmExternalConfig.classList.add('hidden');
        } else if (activeProv === 'ollama') {
            const ollamaInfo = statusData.providers?.ollama;
            if (llmStatusTitle) llmStatusTitle.textContent = '🦙 Ollama Local Server';
            if (isOnline) {
                if (llmProviderDesc) llmProviderDesc.textContent = `Đã kết nối với Ollama (${ollamaInfo?.models?.length || 0} model). Sẵn sàng phục vụ.`;
                if (chatActiveEngineText) chatActiveEngineText.textContent = `Ollama (${ollamaInfo?.current_model || 'Local'})`;
            } else {
                if (llmProviderDesc) llmProviderDesc.textContent = '⚠️ Chưa bật dịch vụ Ollama tại localhost:11434. Đang tự động sử dụng Clarity Local Engine làm dự phòng.';
                if (chatActiveEngineText) chatActiveEngineText.textContent = 'Ollama (Chưa bật ➔ Đang dùng Dự phòng)';
            }
            if (llmExternalConfig) llmExternalConfig.classList.remove('hidden');
            populateModelDropdown(ollamaInfo?.models || []);
        } else if (activeProv === 'lm_studio') {
            const lmInfo = statusData.providers?.lm_studio;
            if (llmStatusTitle) llmStatusTitle.textContent = '🖥️ LM Studio / Local OpenAI API';
            if (isOnline) {
                if (llmProviderDesc) llmProviderDesc.textContent = `Đã kết nối với LM Studio tại ${lmInfo?.host}. Sẵn sàng phục vụ.`;
                if (chatActiveEngineText) chatActiveEngineText.textContent = `LM Studio (${lmInfo?.current_model || 'Local'})`;
            } else {
                if (llmProviderDesc) llmProviderDesc.textContent = '⚠️ Chưa kết nối LM Studio tại localhost:1234. Đang tự động sử dụng Clarity Local Engine làm dự phòng.';
                if (chatActiveEngineText) chatActiveEngineText.textContent = 'LM Studio (Chưa kết nối ➔ Đang dùng Dự phòng)';
            }
            if (llmExternalConfig) llmExternalConfig.classList.remove('hidden');
            populateModelDropdown(lmInfo?.models || []);
        }
    }

    function populateModelDropdown(models) {
        if (!llmModelSelect) return;
        llmModelSelect.innerHTML = '';
        if (models.length === 0) {
            const opt = document.createElement('option');
            opt.value = '';
            opt.textContent = 'Chưa phát hiện model (Chạy "ollama run llama3.2")';
            llmModelSelect.appendChild(opt);
            return;
        }
        models.forEach(m => {
            const opt = document.createElement('option');
            opt.value = m;
            opt.textContent = m;
            llmModelSelect.appendChild(opt);
        });
    }

    if (llmProviderSelect) {
        llmProviderSelect.addEventListener('change', async (e) => {
            const selected = e.target.value;
            showToast(`Đang chuyển sang nguồn AI: ${selected}...`);
            try {
                const res = await fetch('/api/llm/config', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ provider: selected })
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showToast(`✅ Đã kích hoạt nguồn AI: ${selected.toUpperCase()}`);
                    fetchLLMProvidersStatus();
                }
            } catch (err) {
                showToast(`Lỗi chuyển nguồn AI: ${err.message}`, 'error');
            }
        });
    }

    if (btnTestLLMConnection) {
        btnTestLLMConnection.addEventListener('click', async () => {
            llmPingResult.textContent = 'Đang kiểm tra ping...';
            llmPingResult.className = 'llm-ping-result text-muted';
            try {
                const res = await fetch('/api/llm/status');
                const data = await res.json();
                if (data.status === 'success') {
                    const active = data.data.active_provider;
                    const provInfo = data.data.providers?.[active];
                    if (provInfo?.available) {
                        llmPingResult.textContent = `🟢 Kết nối tốt (${provInfo.count || 0} model sẵn sàng)`;
                        llmPingResult.className = 'llm-ping-result highlight-green';
                        showToast(`🟢 Kết nối ${active.toUpperCase()} thành công!`);
                        populateModelDropdown(provInfo.models || []);
                    } else {
                        llmPingResult.textContent = `🔴 Không phản hồi tại ${provInfo?.host}`;
                        llmPingResult.className = 'llm-ping-result text-danger';
                        showToast(`🔴 Không thể kết nối tới ${provInfo?.host}. Hãy khởi động server trước!`, 'error');
                    }
                }
            } catch (err) {
                llmPingResult.textContent = '🔴 Lỗi mạng';
                showToast('Không thể kiểm tra kết nối', 'error');
            }
        });
    }

    // Image Attachment Handlers for Chatbot
    if (btnAttachChatImage && chatFileInput) {
        btnAttachChatImage.addEventListener('click', () => chatFileInput.click());
        chatFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleChatFileAttach(e.target.files[0]);
            }
        });
    }

    function handleChatFileAttach(file) {
        if (!file.type.startsWith('image/')) {
            showToast('Vui lòng chọn tệp hình ảnh!', 'error');
            return;
        }
        currentChatAttachedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            if (chatAttachedThumb) chatAttachedThumb.src = e.target.result;
            if (chatAttachedName) chatAttachedName.textContent = file.name;
            if (chatAttachedSize) chatAttachedSize.textContent = `${Math.round(file.size / 1024)} KB`;
            if (chatAttachedImageBar) chatAttachedImageBar.classList.remove('hidden');
            showToast(`📸 Đã đính kèm ảnh: ${file.name}. Bấm gửi để biến ảnh thành Prompt!`);
        };
        reader.readAsDataURL(file);
    }

    if (btnRemoveAttachedImg) {
        btnRemoveAttachedImg.addEventListener('click', () => {
            currentChatAttachedFile = null;
            if (chatFileInput) chatFileInput.value = '';
            if (chatAttachedImageBar) chatAttachedImageBar.classList.add('hidden');
        });
    }

    // Drag-and-drop on Chat Box
    if (chatDropTarget) {
        ['dragenter', 'dragover'].forEach(name => {
            chatDropTarget.addEventListener(name, (e) => {
                e.preventDefault();
                chatDropTarget.classList.add('dragover');
            });
        });
        ['dragleave', 'drop'].forEach(name => {
            chatDropTarget.addEventListener(name, (e) => {
                e.preventDefault();
                chatDropTarget.classList.remove('dragover');
            });
        });
        chatDropTarget.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt.files && dt.files[0]) {
                handleChatFileAttach(dt.files[0]);
            }
        });
    }

    // Clipboard Paste (Ctrl+V) on Chatbot Tab
    window.addEventListener('paste', (e) => {
        if (!viewChatbot || viewChatbot.classList.contains('hidden')) return;
        const items = e.clipboardData?.items;
        if (!items) return;
        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                const file = items[i].getAsFile();
                if (file) {
                    handleChatFileAttach(file);
                    showToast('📋 Đã dán ảnh từ Clipboard vào khung chat!');
                    break;
                }
            }
        }
    });

    // Chat Input Text Auto-resize & Enter to Send
    if (chatInputText) {
        chatInputText.addEventListener('input', () => {
            chatInputText.style.height = 'auto';
            chatInputText.style.height = Math.min(chatInputText.scrollHeight, 120) + 'px';
        });

        chatInputText.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    if (btnSendChatMessage) {
        btnSendChatMessage.addEventListener('click', sendChatMessage);
    }

    // Topic Buttons in Sidebar
    document.querySelectorAll('.chat-topic-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const query = btn.getAttribute('data-query');
            if (query && chatInputText) {
                chatInputText.value = query;
                sendChatMessage();
            }
        });
    });

    // Clear Chat History
    if (btnClearChatHistory) {
        btnClearChatHistory.addEventListener('click', () => {
            chatConversationHistory = [];
            if (chatMessagesContainer) {
                chatMessagesContainer.innerHTML = `
                    <div class="chat-bubble-row bot">
                        <div class="chat-avatar bot-avatar">
                            <i class="fa-solid fa-sparkles"></i>
                        </div>
                        <div class="chat-bubble bot-bubble">
                            <div class="chat-bubble-content">
                                <p>Đã làm mới cuộc trò chuyện. Hãy hỏi tôi về kỹ thuật nhiếp ảnh, bảng màu hoặc đính kèm ảnh để biến thành prompt!</p>
                            </div>
                        </div>
                    </div>
                `;
            }
            showToast('🧹 Đã xóa lịch sử trò chuyện!');
        });
    }

    // Main Send Message Function
    async function sendChatMessage() {
        if (isChatProcessing) return;

        const text = chatInputText ? chatInputText.value.trim() : '';
        const attachedFile = currentChatAttachedFile;

        if (!text && !attachedFile) {
            showToast('Vui lòng nhập tin nhắn hoặc đính kèm ảnh!', 'error');
            return;
        }

        // Render User Message Bubble
        appendUserMessageBubble(text, attachedFile);

        // Clear input and attached preview
        if (chatInputText) {
            chatInputText.value = '';
            chatInputText.style.height = 'auto';
        }
        currentChatAttachedFile = null;
        if (chatFileInput) chatFileInput.value = '';
        if (chatAttachedImageBar) chatAttachedImageBar.classList.add('hidden');

        // Render Typing Indicator Bubble
        const typingId = appendTypingIndicator();
        isChatProcessing = true;
        if (btnSendChatMessage) btnSendChatMessage.disabled = true;

        try {
            const formData = new FormData();
            formData.append('message', text);
            if (attachedFile) {
                formData.append('image', attachedFile);
            }
            if (chatConversationHistory.length > 0) {
                formData.append('history', JSON.stringify(chatConversationHistory.slice(-10)));
            }

            const res = await fetch('/api/llm/chat', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            removeTypingIndicator(typingId);

            if (data.status === 'success') {
                appendBotMessageBubble(data.reply, data.prompt_data, attachedFile, data.search_results, data.entity_info);
                chatConversationHistory.push({ role: 'user', content: text || 'Phân tích hình ảnh này' });
                chatConversationHistory.push({ role: 'assistant', content: data.reply });
            } else {
                throw new Error(data.message || 'Lỗi khi trò chuyện với AI');
            }
        } catch (err) {
            console.error('Chat error:', err);
            removeTypingIndicator(typingId);
            appendBotMessageBubble(`⚠️ **Lỗi:** Không thể kết nối với mô hình AI (${err.message}). Vui lòng thử lại!`);
        } finally {
            isChatProcessing = false;
            if (btnSendChatMessage) btnSendChatMessage.disabled = false;
            if (chatInputText) chatInputText.focus();
        }
    }

    function appendUserMessageBubble(text, file) {
        if (!chatMessagesContainer) return;
        const row = document.createElement('div');
        row.className = 'chat-bubble-row user';

        let imgHtml = '';
        if (file) {
            const previewUrl = URL.createObjectURL(file);
            imgHtml = `
                <div class="user-msg-image-wrap">
                    <img src="${previewUrl}" alt="Ảnh tải lên" class="user-msg-image-thumb">
                    <button type="button" class="btn-chat-bubble-similar" title="Tìm các ảnh tương tự ảnh này">
                        <i class="fa-solid fa-magnifying-glass-plus"></i> Tìm Ảnh Tương Tự
                    </button>
                </div>
            `;
        }

        const msgContent = text ? `<p>${escapeHtml(text).replace(/\n/g, '<br>')}</p>` : '';

        row.innerHTML = `
            <div class="chat-avatar user-avatar">
                <i class="fa-solid fa-user"></i>
            </div>
            <div class="chat-bubble user-bubble">
                <div class="chat-bubble-content">
                    ${imgHtml}
                    ${msgContent}
                </div>
            </div>
        `;

        if (file) {
            const btnSim = row.querySelector('.btn-chat-bubble-similar');
            if (btnSim) {
                btnSim.addEventListener('click', () => {
                    if (typeof window.triggerReverseImageSearchWithFile === 'function') {
                        window.triggerReverseImageSearchWithFile(file);
                    }
                });
            }
        }

        chatMessagesContainer.appendChild(row);
        chatMessagesContainer.scrollTop = chatMessagesContainer.scrollHeight;
    }

    function appendTypingIndicator() {
        if (!chatMessagesContainer) return null;
        const id = 'typing_' + Date.now();
        const row = document.createElement('div');
        row.className = 'chat-bubble-row bot';
        row.id = id;
        row.innerHTML = `
            <div class="chat-avatar bot-avatar">
                <i class="fa-solid fa-wand-magic-sparkles"></i>
            </div>
            <div class="chat-bubble bot-bubble">
                <div class="typing-indicator">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                </div>
            </div>
        `;
        chatMessagesContainer.appendChild(row);
        chatMessagesContainer.scrollTop = chatMessagesContainer.scrollHeight;
        return id;
    }

    function removeTypingIndicator(id) {
        if (!id) return;
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function appendBotMessageBubble(replyMarkdown, promptData, originalFile, searchResults, entityInfo = null) {
        if (!chatMessagesContainer) return;

        const row = document.createElement('div');
        row.className = 'chat-bubble-row bot';

        const parsedContent = parseSimpleMarkdown(replyMarkdown);

        let searchGridHtml = '';
        if (searchResults && searchResults.length > 0) {
            const cardsHtml = searchResults.map(r => {
                const isWeb = !!r.is_web;
                const charTag = r.character_tag ? `<span style="color:#fbbf24; font-weight:700;">${r.character_icon || '⚡'} ${escapeHtml(r.character_tag)}</span> · ` : '';
                const sourceTag = isWeb ? `🌐 ${charTag}${r.source_site || r.engine || 'Web'}` : `📁 ${charTag}Thư viện`;
                return `
                    <div class="chat-search-card" data-url="${escapeHtml(r.url)}" data-filename="${escapeHtml(r.filename)}" data-path="${escapeHtml(r.path || '')}" data-percent="${r.match_percent || 0}" data-category="${escapeHtml(r.category || '')}" data-size="${r.size_kb || 0}" data-dim="${r.width ? r.width + 'x' + r.height : ''}" data-isweb="${isWeb}" data-source="${escapeHtml(r.source_site || '')}" data-sourceurl="${escapeHtml(r.source_url || '')}" data-engine="${escapeHtml(r.engine || '')}">
                        <img src="${escapeHtml(r.thumbnail || r.url)}" alt="${escapeHtml(r.filename)}" class="chat-search-thumb" loading="lazy" />
                        <span class="chat-search-badge">${r.match_percent}%</span>
                        <div class="chat-search-title" title="${escapeHtml(r.title || r.filename)}">${escapeHtml(r.title || r.filename)}</div>
                        <div style="font-size: 10px; color: #94a3b8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${sourceTag}</div>
                    </div>
                `;
            }).join('');

            searchGridHtml = `
                <div class="chat-search-bubble-wrap">
                    <div style="font-size:12px; font-weight:700; color:#38bdf8; margin-bottom:6px; display:flex; align-items:center; justify-content:space-between;">
                        <span><i class="fa-solid fa-images"></i> Kết quả tìm kiếm CLIP AI (${searchResults.length} ảnh):</span>
                        <button type="button" class="btn-chat-open-studio" style="background:none; border:none; color:#c084fc; font-size:11px; font-weight:700; cursor:pointer; text-decoration:underline;">Mở Studio Tìm Kiếm <i class="fa-solid fa-arrow-up-right-from-square"></i></button>
                    </div>
                    <div class="chat-search-grid">
                        ${cardsHtml}
                    </div>
                </div>
            `;
        }

        let entityChipsHtml = '';
        if (entityInfo && entityInfo.characters && entityInfo.characters.length > 0) {
            const chips = entityInfo.characters.slice(0, 8).map(ch => `
                <button type="button" class="chat-entity-chip" data-search="${escapeHtml(ch.search_query)}" data-name="${escapeHtml(ch.name)}" style="padding: 4px 10px; border-radius: 6px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.15); color: #fff; font-size: 11px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 4px;">
                    ${ch.icon || '⚡'} ${escapeHtml(ch.name)}
                </button>
            `).join('');

            entityChipsHtml = `
                <div class="chat-entity-chips-box" style="margin-top: 10px; padding: 10px 12px; border-radius: 10px; background: rgba(139, 92, 246, 0.1); border: 1px solid rgba(139, 92, 246, 0.25);">
                    <div style="font-size: 11px; font-weight: 700; color: #a78bfa; margin-bottom: 6px; text-transform: uppercase;">
                        <i class="fa-solid fa-users"></i> Nhân vật ${escapeHtml(entityInfo.title)}:
                    </div>
                    <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                        ${chips}
                    </div>
                </div>
            `;
        }

        let actionsHtml = '';
        if (promptData && promptData.generated_prompt) {
            actionsHtml = `
                <div class="chat-prompt-actions-row">
                    <button type="button" class="btn-chat-cta btn-transfer-t2i" title="Chuyển prompt sang Studio Tạo Ảnh">
                        <i class="fa-solid fa-wand-magic-sparkles"></i> Sử Dụng Cho Tạo Ảnh (T2I)
                    </button>
                    <button type="button" class="btn-chat-cta btn-chat-cta-purple btn-transfer-i2i" title="Nạp ảnh và prompt sang Image-to-Image">
                        <i class="fa-solid fa-image"></i> Chuyển Sang Image-to-Image
                    </button>
                    <button type="button" class="btn-chat-cta btn-copy-chat-prompt" title="Sao chép prompt">
                        <i class="fa-regular fa-copy"></i> Sao Chép Prompt
                    </button>
                </div>
            `;
        }

        row.innerHTML = `
            <div class="chat-avatar bot-avatar">
                <i class="fa-solid fa-wand-magic-sparkles"></i>
            </div>
            <div class="chat-bubble bot-bubble">
                <div class="chat-bubble-content">
                    ${parsedContent}
                    ${entityChipsHtml}
                    ${searchGridHtml}
                    ${actionsHtml}
                </div>
            </div>
        `;

        // Wire Character Chips in Chat
        row.querySelectorAll('.chat-entity-chip').forEach(btn => {
            btn.addEventListener('click', () => {
                const s = btn.dataset.search;
                if (typeof window.switchToVisualSearchTab === 'function') {
                    window.switchToVisualSearchTab();
                }
                if (vsearchKeywordInput) vsearchKeywordInput.value = btn.dataset.name || s;
                executeKeywordSearch(s);
            });
        });

        // Wire Search Cards in Chat
        row.querySelectorAll('.chat-search-card').forEach(card => {
            card.addEventListener('click', () => {
                const item = {
                    url: card.dataset.url,
                    filename: card.dataset.filename,
                    path: card.dataset.path,
                    match_percent: card.dataset.percent,
                    category: card.dataset.category,
                    size_kb: card.dataset.size,
                    width: card.dataset.dim ? card.dataset.dim.split('x')[0] : 512,
                    height: card.dataset.dim ? card.dataset.dim.split('x')[1] : 512,
                    is_web: card.dataset.isweb === 'true',
                    source_site: card.dataset.source,
                    source_url: card.dataset.sourceurl,
                    engine: card.dataset.engine
                };
                if (typeof window.openVisualSearchLightbox === 'function') {
                    window.openVisualSearchLightbox(item);
                }
            });
        });

        const btnOpenStudio = row.querySelector('.btn-chat-open-studio');
        if (btnOpenStudio) {
            btnOpenStudio.addEventListener('click', () => {
                if (typeof window.switchToVisualSearchTab === 'function') {
                    window.switchToVisualSearchTab();
                }
            });
        }

        // Wire Action Buttons
        if (promptData) {
            const btnT2i = row.querySelector('.btn-transfer-t2i');
            if (btnT2i) {
                btnT2i.addEventListener('click', () => {
                    switchAppTab('generator');
                    setGenMode('t2i');
                    if (genPrompt) genPrompt.value = promptData.generated_prompt;
                    if (genNegativePrompt && promptData.negative_prompt) genNegativePrompt.value = promptData.negative_prompt;
                    if (genStylePreset && promptData.style_preset) genStylePreset.value = promptData.style_preset;
                    showToast('🎨 Đã nạp Prompt & Phong Cách sang Tạo Ảnh AI (T2I)!');
                    if (genPrompt) genPrompt.focus();
                });
            }

            const btnI2i = row.querySelector('.btn-transfer-i2i');
            if (btnI2i) {
                btnI2i.addEventListener('click', () => {
                    switchAppTab('generator');
                    setGenMode('i2i');
                    if (genPrompt) genPrompt.value = promptData.generated_prompt;
                    if (genNegativePrompt && promptData.negative_prompt) genNegativePrompt.value = promptData.negative_prompt;
                    if (genStylePreset && promptData.style_preset) genStylePreset.value = promptData.style_preset;

                    if (originalFile) {
                        handleGenFileSelect(originalFile);
                    }
                    showToast('🖼️ Đã nạp ảnh nguồn và Prompt sang Image-to-Image (I2I)!');
                    if (genPrompt) genPrompt.focus();
                });
            }

            const btnCopy = row.querySelector('.btn-copy-chat-prompt');
            if (btnCopy) {
                btnCopy.addEventListener('click', () => {
                    navigator.clipboard.writeText(promptData.generated_prompt).then(() => {
                        showToast('📋 Đã sao chép Prompt vào bộ nhớ tạm!');
                    }).catch(() => {
                        showToast('Không thể sao chép tự động', 'error');
                    });
                });
            }
        }

        chatMessagesContainer.appendChild(row);
        chatMessagesContainer.scrollTop = chatMessagesContainer.scrollHeight;
    }

    // Delegated click handler on color swatch chips to copy HEX
    if (chatMessagesContainer) {
        chatMessagesContainer.addEventListener('click', (e) => {
            const chip = e.target.closest('.color-swatch-chip');
            if (chip) {
                const hexMatch = chip.textContent.match(/#[0-9A-Fa-f]{6}/);
                if (hexMatch) {
                    const hex = hexMatch[0];
                    navigator.clipboard.writeText(hex).then(() => {
                        showToast(`🎨 Đã sao chép mã màu: ${hex}!`);
                    });
                }
            }
        });
    }

    // Markdown Parser Helper for Chatbot
    function parseSimpleMarkdown(md) {
        if (!md) return '';

        // Code blocks: ```lang\ncode\n```
        let html = md.replace(/```([\w]*)\n([\s\S]*?)```/g, (match, lang, code) => {
            const cleanCode = code.trim();
            return `<div class="code-block-wrap"><button type="button" class="btn-copy-code" onclick="navigator.clipboard.writeText(this.nextElementSibling.innerText); window.showToast('📋 Đã sao chép prompt!');"><i class="fa-regular fa-copy"></i> Sao Chép</button><pre><code class="language-${lang}">${escapeHtml(cleanCode)}</code></pre></div>`;
        });

        // Inline code `code`
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Headers
        html = html.replace(/^### (.*$)/gim, '<h4>$1</h4>');
        html = html.replace(/^## (.*$)/gim, '<h3>$1</h3>');
        html = html.replace(/^# (.*$)/gim, '<h2>$1</h2>');

        // Bold & Italic
        html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
        html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

        // Blockquotes
        html = html.replace(/^> (.*$)/gim, '<blockquote>$1</blockquote>');

        // Horizontal rules
        html = html.replace(/^---$/gim, '<hr style="border:none; border-top:1px solid rgba(255,255,255,0.1); margin:12px 0;">');

        // Lists
        html = html.replace(/^\- (.*$)/gim, '<li>$1</li>');
        html = html.replace(/^\d+\. (.*$)/gim, '<li>$1</li>');

        // Wrap list items
        html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');

        // Paragraphs
        const paragraphs = html.split(/\n{2,}/);
        html = paragraphs.map(p => {
            p = p.trim();
            if (!p) return '';
            if (p.startsWith('<h') || p.startsWith('<pre') || p.startsWith('<ul') || p.startsWith('<blockquote') || p.startsWith('<hr')) {
                return p;
            }
            return `<p>${p.replace(/\n/g, '<br>')}</p>`;
        }).join('');

        return html;
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    // ========================================================================
    // 13B. TÌM KIẾM HÌNH ẢNH THÔNG MINH (KEYWORD & REVERSE SIMILARITY SEARCH - CLIP)
    // ========================================================================
    const btnChatSubtabConv = document.getElementById('btnChatSubtabConv');
    const btnChatSubtabSearch = document.getElementById('btnChatSubtabSearch');
    const panelChatConversation = document.getElementById('panelChatConversation');
    const panelVisualSearch = document.getElementById('panelVisualSearch');
    const searchEngineStatusBadge = document.getElementById('searchEngineStatusBadge');

    // Sidebar search
    const sidebarSearchInput = document.getElementById('sidebarSearchInput');
    const btnSidebarSearch = document.getElementById('btnSidebarSearch');
    const searchIndexedCount = document.getElementById('searchIndexedCount');
    const btnSidebarReindex = document.getElementById('btnSidebarReindex');

    // Visual Search Studio DOM
    const btnSearchModeText = document.getElementById('btnSearchModeText');
    const btnSearchModeImage = document.getElementById('btnSearchModeImage');
    const searchControlsKeyword = document.getElementById('searchControlsKeyword');
    const searchControlsImage = document.getElementById('searchControlsImage');

    const vsearchKeywordInput = document.getElementById('vsearchKeywordInput');
    const btnClearVsearchKeyword = document.getElementById('btnClearVsearchKeyword');
    const btnExecKeywordSearch = document.getElementById('btnExecKeywordSearch');

    const vsearchImageDropzone = document.getElementById('vsearchImageDropzone');
    const vsearchImageFileInput = document.getElementById('vsearchImageFileInput');
    const vsearchDropzoneEmpty = document.getElementById('vsearchDropzoneEmpty');
    const vsearchDropzonePreview = document.getElementById('vsearchDropzonePreview');
    const vsearchTargetThumb = document.getElementById('vsearchTargetThumb');
    const vsearchTargetName = document.getElementById('vsearchTargetName');
    const vsearchTargetDim = document.getElementById('vsearchTargetDim');
    const vsearchTargetSize = document.getElementById('vsearchTargetSize');
    const btnRemoveTargetImg = document.getElementById('btnRemoveTargetImg');
    const btnExecSimilarSearch = document.getElementById('btnExecSimilarSearch');

    const vsearchCategorySelect = document.getElementById('vsearchCategorySelect');
    const vsearchMinScore = document.getElementById('vsearchMinScore');
    const vsearchMinScoreVal = document.getElementById('vsearchMinScoreVal');
    const vsearchLimitSelect = document.getElementById('vsearchLimitSelect');
    const btnVsearchReindex = document.getElementById('btnVsearchReindex');

    const vsearchSummaryText = document.getElementById('vsearchSummaryText');
    const vsearchBadgeCount = document.getElementById('vsearchBadgeCount');
    const vsearchResultsGrid = document.getElementById('vsearchResultsGrid');

    // Lightbox Modal DOM
    const vsearchLightboxModal = document.getElementById('vsearchLightboxModal');
    const vsearchLightboxBackdrop = document.getElementById('vsearchLightboxBackdrop');
    const btnCloseLightbox = document.getElementById('btnCloseLightbox');
    const lightboxImage = document.getElementById('lightboxImage');
    const lightboxMatchBadge = document.getElementById('lightboxMatchBadge');
    const lightboxFilename = document.getElementById('lightboxFilename');
    const lightboxCategory = document.getElementById('lightboxCategory');
    const lightboxDimensions = document.getElementById('lightboxDimensions');
    const lightboxFileSize = document.getElementById('lightboxFileSize');
    const lightboxSourceRow = document.getElementById('lightboxSourceRow');
    const lightboxSourceLinkRow = document.getElementById('lightboxSourceLinkRow');
    const lightboxSourceLink = document.getElementById('lightboxSourceLink');
    const btnLightboxSearchSimilar = document.getElementById('btnLightboxSearchSimilar');
    const btnLightboxSendEnhance = document.getElementById('btnLightboxSendEnhance');
    const btnLightboxSendBgRemover = document.getElementById('btnLightboxSendBgRemover');
    const btnLightboxSendChat = document.getElementById('btnLightboxSendChat');
    const btnLightboxSendGen = document.getElementById('btnLightboxSendGen');
    const btnLightboxSaveLibrary = document.getElementById('btnLightboxSaveLibrary');
    const btnLightboxDownload = document.getElementById('btnLightboxDownload');

    // Scope selection DOM
    const btnScopeAll = document.getElementById('btnScopeAll');
    const btnScopeWeb = document.getElementById('btnScopeWeb');
    const btnScopeLocal = document.getElementById('btnScopeLocal');
    const vsearchWebSourceSelect = document.getElementById('vsearchWebSourceSelect');
    const filterWebSourceWrap = document.getElementById('filterWebSourceWrap');
    const filterCategoryWrap = document.getElementById('filterCategoryWrap');

    let currentSearchScope = 'all'; // 'all', 'web', 'local'
    let currentWebSource = 'all'; // 'all', 'bing', 'wikimedia', 'flickr'
    let currentVsearchTargetFile = null;
    let currentVsearchTargetUrl = null;
    let currentVsearchActiveItem = null;
    let isVsearching = false;
    let hasLoadedInitialIndex = false;

    // Scope switching
    function setSearchScope(scope) {
        currentSearchScope = scope;
        [btnScopeAll, btnScopeWeb, btnScopeLocal].forEach(b => {
            if (b) b.classList.toggle('active', b.dataset.scope === scope);
        });

        if (scope === 'web') {
            if (filterWebSourceWrap) filterWebSourceWrap.classList.remove('hidden');
            if (filterCategoryWrap) filterCategoryWrap.classList.add('hidden');
        } else if (scope === 'local') {
            if (filterWebSourceWrap) filterWebSourceWrap.classList.add('hidden');
            if (filterCategoryWrap) filterCategoryWrap.classList.remove('hidden');
        } else {
            if (filterWebSourceWrap) filterWebSourceWrap.classList.remove('hidden');
            if (filterCategoryWrap) filterCategoryWrap.classList.remove('hidden');
        }

        // Re-execute active search
        const currentKeyword = vsearchKeywordInput?.value?.trim();
        if (currentKeyword) {
            executeKeywordSearch(currentKeyword);
        } else if (currentVsearchTargetFile || currentVsearchTargetUrl) {
            executeSimilarSearch();
        }
    }

    if (btnScopeAll) btnScopeAll.addEventListener('click', () => setSearchScope('all'));
    if (btnScopeWeb) btnScopeWeb.addEventListener('click', () => setSearchScope('web'));
    if (btnScopeLocal) btnScopeLocal.addEventListener('click', () => setSearchScope('local'));

    if (vsearchWebSourceSelect) {
        vsearchWebSourceSelect.addEventListener('change', () => {
            currentWebSource = vsearchWebSourceSelect.value;
            const currentKeyword = vsearchKeywordInput?.value?.trim();
            if (currentKeyword) {
                executeKeywordSearch(currentKeyword);
            } else if (currentVsearchTargetFile || currentVsearchTargetUrl) {
                executeSimilarSearch();
            }
        });
    }

    // 1. Sub-tab Navigation
    function switchChatSubtab(subtab) {
        if (subtab === 'conv') {
            if (btnChatSubtabConv) btnChatSubtabConv.classList.add('active');
            if (btnChatSubtabSearch) btnChatSubtabSearch.classList.remove('active');
            if (panelChatConversation) panelChatConversation.classList.remove('hidden');
            if (panelVisualSearch) panelVisualSearch.classList.add('hidden');
        } else if (subtab === 'search') {
            if (btnChatSubtabSearch) btnChatSubtabSearch.classList.add('active');
            if (btnChatSubtabConv) btnChatSubtabConv.classList.remove('active');
            if (panelVisualSearch) panelVisualSearch.classList.remove('hidden');
            if (panelChatConversation) panelChatConversation.classList.add('hidden');

            if (!hasLoadedInitialIndex) {
                hasLoadedInitialIndex = true;
                fetchVisualSearchStats();
                executeKeywordSearch('dragon');
            }
        }
    }

    if (btnChatSubtabConv) {
        btnChatSubtabConv.addEventListener('click', () => switchChatSubtab('conv'));
    }
    if (btnChatSubtabSearch) {
        btnChatSubtabSearch.addEventListener('click', () => switchChatSubtab('search'));
    }
    window.switchToVisualSearchTab = () => switchChatSubtab('search');

    // 2. Search Mode Switching (Keyword vs Image)
    function setVisualSearchMode(mode) {
        if (mode === 'text') {
            if (btnSearchModeText) btnSearchModeText.classList.add('active');
            if (btnSearchModeImage) btnSearchModeImage.classList.remove('active');
            if (searchControlsKeyword) searchControlsKeyword.classList.remove('hidden');
            if (searchControlsImage) searchControlsImage.classList.add('hidden');
            if (vsearchKeywordInput) vsearchKeywordInput.focus();
        } else if (mode === 'image') {
            if (btnSearchModeImage) btnSearchModeImage.classList.add('active');
            if (btnSearchModeText) btnSearchModeText.classList.remove('active');
            if (searchControlsImage) searchControlsImage.classList.remove('hidden');
            if (searchControlsKeyword) searchControlsKeyword.classList.add('hidden');
        }
    }

    if (btnSearchModeText) {
        btnSearchModeText.addEventListener('click', () => setVisualSearchMode('text'));
    }
    if (btnSearchModeImage) {
        btnSearchModeImage.addEventListener('click', () => setVisualSearchMode('image'));
    }

    // 3. Keyword Search Execution
    async function executeKeywordSearch(query) {
        const q = (query || (vsearchKeywordInput ? vsearchKeywordInput.value : '')).trim();
        if (!q) {
            showToast('Vui lòng nhập từ khóa tìm kiếm!', 'error');
            return;
        }

        if (vsearchKeywordInput) {
            vsearchKeywordInput.value = q;
            if (btnClearVsearchKeyword) btnClearVsearchKeyword.classList.remove('hidden');
        }

        if (isVsearching) return;
        isVsearching = true;
        renderVisualSearchSkeleton();

        const limit = vsearchLimitSelect ? parseInt(vsearchLimitSelect.value) : 18;
        const minPct = vsearchMinScore ? parseInt(vsearchMinScore.value) : 15;
        const minScore = (minPct / 100.0);
        const category = vsearchCategorySelect ? vsearchCategorySelect.value : 'all';

        const startTime = Date.now();

        try {
            const res = await fetch('/api/search/text', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: q,
                    limit: limit,
                    min_score: minScore,
                    category: category,
                    scope: currentSearchScope,
                    web_source: currentWebSource
                })
            });

            const data = await res.json();
            const elapsed = ((Date.now() - startTime) / 1000).toFixed(2);

            if (data.status === 'success') {
                if (data.entity_info) {
                    renderEntityKnowledgeCard(data.entity_info);
                } else {
                    const entCard = document.getElementById('vsearchEntityCard');
                    if (entCard) entCard.classList.add('hidden');
                }

                const scopeLabel = currentSearchScope === 'web' ? 'Web Toàn Cầu' : (currentSearchScope === 'local' ? 'Thư Viện Máy' : 'Toàn Cầu (Web + Máy)');
                renderVisualSearchResults(data.results, `${scopeLabel} · Từ khóa: "${q}"`, elapsed, data.entity_info);
            } else {
                throw new Error(data.message || 'Lỗi tìm kiếm');
            }
        } catch (err) {
            console.error('Visual keyword search error:', err);
            renderVisualSearchEmpty(`Lỗi tìm kiếm: ${err.message}. Vui lòng thử lại!`);
            showToast('Lỗi tìm kiếm: ' + err.message, 'error');
        } finally {
            isVsearching = false;
        }
    }

    // 3b. AI Franchise & Entity Knowledge Card Renderer
    function renderEntityKnowledgeCard(entityInfo) {
        const card = document.getElementById('vsearchEntityCard');
        if (!card) return;
        if (!entityInfo) {
            card.classList.add('hidden');
            return;
        }

        const activeId = entityInfo.active_character_id || 'all';
        const chipsHtml = (entityInfo.characters || []).map(ch => {
            const isActive = (ch.id === activeId);
            return `
                <button type="button" class="entity-char-chip ${isActive ? 'active' : ''}" data-char-id="${escapeHtml(ch.id)}" data-query="${escapeHtml(ch.search_query)}" title="${escapeHtml(ch.vietnamese_name || ch.name)}">
                    <span class="char-icon">${ch.icon || '⚡'}</span>
                    <span class="char-name">${escapeHtml(ch.name)}</span>
                    ${ch.badge ? `<span class="char-badge-sm">${escapeHtml(ch.badge)}</span>` : ''}
                </button>
            `;
        }).join('');

        card.innerHTML = `
            <div class="entity-top-row">
                <div class="entity-icon-orb">${entityInfo.icon || '🐉'}</div>
                <div class="entity-meta-wrap">
                    <div class="entity-badges-row">
                        <span class="entity-category-tag"><i class="fa-solid fa-sparkles"></i> ${escapeHtml(entityInfo.category || 'Vũ Trụ AI')}</span>
                        <span class="entity-status-pill"><i class="fa-solid fa-award"></i> ${escapeHtml(entityInfo.badge || 'Franchise Nhận Diện')}</span>
                    </div>
                    <h3 class="entity-title-main">
                        ${escapeHtml(entityInfo.title)}
                        ${entityInfo.original_title ? `<span style="font-size: 13px; font-weight: normal; color: #94a3b8;">(${escapeHtml(entityInfo.original_title)})</span>` : ''}
                    </h3>
                    <div class="entity-creator-text">
                        Tác giả & Xuất bản: <strong>${escapeHtml(entityInfo.creator || '')}</strong>
                    </div>
                    <p class="entity-desc-text">${escapeHtml(entityInfo.description || '')}</p>
                </div>
            </div>
            <div class="entity-characters-section">
                <div class="entity-characters-header">
                    <span class="entity-characters-label"><i class="fa-solid fa-users"></i> Khám Phá Nhân Vật & Yếu Tố Điển Hình:</span>
                </div>
                <div class="entity-char-chips-row">
                    ${chipsHtml}
                </div>
            </div>
        `;

        card.classList.remove('hidden');

        // Wire character chip clicks
        card.querySelectorAll('.entity-char-chip').forEach(btn => {
            btn.addEventListener('click', () => {
                const subQuery = btn.dataset.query;
                const charId = btn.dataset.charId;
                card.querySelectorAll('.entity-char-chip').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');

                if (vsearchKeywordInput) {
                    if (charId === 'all') {
                        vsearchKeywordInput.value = entityInfo.title.split('(')[0].trim();
                    } else {
                        const nameText = btn.querySelector('.char-name')?.textContent || '';
                        vsearchKeywordInput.value = `${entityInfo.title.split('(')[0].trim()} ${nameText}`;
                    }
                }
                executeKeywordSearch(subQuery);
            });
        });
    }

    if (btnExecKeywordSearch) {
        btnExecKeywordSearch.addEventListener('click', () => executeKeywordSearch());
    }

    if (vsearchKeywordInput) {
        vsearchKeywordInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                executeKeywordSearch();
            }
        });

        vsearchKeywordInput.addEventListener('input', () => {
            if (btnClearVsearchKeyword) {
                btnClearVsearchKeyword.classList.toggle('hidden', !vsearchKeywordInput.value);
            }
        });
    }

    if (btnClearVsearchKeyword) {
        btnClearVsearchKeyword.addEventListener('click', () => {
            if (vsearchKeywordInput) {
                vsearchKeywordInput.value = '';
                vsearchKeywordInput.focus();
            }
            btnClearVsearchKeyword.classList.add('hidden');
        });
    }

    // Quick suggestion chips
    document.querySelectorAll('.vsearch-quick-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const q = chip.dataset.query;
            if (q) executeKeywordSearch(q);
        });
    });

    // Sidebar search triggers
    if (btnSidebarSearch && sidebarSearchInput) {
        const runSidebarSearch = () => {
            const q = sidebarSearchInput.value.trim();
            if (!q) return;
            switchChatSubtab('search');
            setVisualSearchMode('text');
            executeKeywordSearch(q);
        };
        btnSidebarSearch.addEventListener('click', runSidebarSearch);
        sidebarSearchInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                runSidebarSearch();
            }
        });
    }

    document.querySelectorAll('.search-tag-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const q = chip.dataset.search;
            if (q) {
                switchChatSubtab('search');
                setVisualSearchMode('text');
                executeKeywordSearch(q);
            }
        });
    });

    // 4. Reverse Image Search (Similar Image) Execution
    async function executeSimilarSearch() {
        if (!currentVsearchTargetFile && !currentVsearchTargetUrl) {
            showToast('Vui lòng chọn hoặc tải lên một bức ảnh mục tiêu!', 'error');
            return;
        }

        if (isVsearching) return;
        isVsearching = true;
        renderVisualSearchSkeleton();

        const limit = vsearchLimitSelect ? parseInt(vsearchLimitSelect.value) : 18;
        const minPct = vsearchMinScore ? parseInt(vsearchMinScore.value) : 20;
        const minSimilarity = (minPct / 100.0);
        const category = vsearchCategorySelect ? vsearchCategorySelect.value : 'all';

        const startTime = Date.now();
        const formData = new FormData();
        formData.append('limit', limit);
        formData.append('min_similarity', minSimilarity);
        formData.append('category', category);
        formData.append('exclude_self', 'true');
        formData.append('scope', currentSearchScope);
        formData.append('web_source', currentWebSource);

        if (currentVsearchTargetFile) {
            formData.append('image', currentVsearchTargetFile);
        } else if (currentVsearchTargetUrl) {
            formData.append('image_url', currentVsearchTargetUrl);
        }

        try {
            const res = await fetch('/api/search/similar', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            const elapsed = ((Date.now() - startTime) / 1000).toFixed(2);

            if (data.status === 'success') {
                const targetName = currentVsearchTargetFile ? currentVsearchTargetFile.name : (currentVsearchTargetUrl ? currentVsearchTargetUrl.split('/').pop() : 'Ảnh mục tiêu');
                const scopeLabel = currentSearchScope === 'web' ? 'Web Toàn Cầu' : (currentSearchScope === 'local' ? 'Thư Viện Máy' : 'Toàn Cầu (Web + Máy)');
                renderVisualSearchResults(data.results, `${scopeLabel} · Ảnh tương tự: "${targetName}"`, elapsed);
            } else {
                throw new Error(data.message || 'Lỗi tìm kiếm ảnh tương tự');
            }
        } catch (err) {
            console.error('Visual similar search error:', err);
            renderVisualSearchEmpty(`Lỗi tìm kiếm ảnh tương tự: ${err.message}.`);
            showToast('Lỗi: ' + err.message, 'error');
        } finally {
            isVsearching = false;
        }
    }

    if (btnExecSimilarSearch) {
        btnExecSimilarSearch.addEventListener('click', executeSimilarSearch);
    }

    function setVisualSearchTargetFile(file) {
        if (!file) return;
        currentVsearchTargetFile = file;
        currentVsearchTargetUrl = null;

        if (vsearchDropzoneEmpty) vsearchDropzoneEmpty.classList.add('hidden');
        if (vsearchDropzonePreview) vsearchDropzonePreview.classList.remove('hidden');

        if (vsearchTargetThumb) {
            vsearchTargetThumb.src = URL.createObjectURL(file);
        }
        if (vsearchTargetName) vsearchTargetName.textContent = file.name;
        if (vsearchTargetSize) vsearchTargetSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;

        const img = new Image();
        img.onload = () => {
            if (vsearchTargetDim) vsearchTargetDim.textContent = `${img.naturalWidth} x ${img.naturalHeight} px`;
        };
        img.src = URL.createObjectURL(file);

        if (btnExecSimilarSearch) btnExecSimilarSearch.disabled = false;
        showToast('🎯 Đã nạp ảnh mục tiêu, bấm "Tìm Kiếm Ảnh Tương Tự" để quét!');
    }

    function setVisualSearchTargetUrl(url, name, dimensions, sizeKb) {
        if (!url) return;
        currentVsearchTargetUrl = url;
        currentVsearchTargetFile = null;

        if (vsearchDropzoneEmpty) vsearchDropzoneEmpty.classList.add('hidden');
        if (vsearchDropzonePreview) vsearchDropzonePreview.classList.remove('hidden');

        if (vsearchTargetThumb) vsearchTargetThumb.src = url;
        if (vsearchTargetName) vsearchTargetName.textContent = name || url.split('/').pop();
        if (vsearchTargetSize) vsearchTargetSize.textContent = sizeKb ? `${sizeKb} KB` : '';
        if (vsearchTargetDim) vsearchTargetDim.textContent = dimensions || '';

        if (btnExecSimilarSearch) btnExecSimilarSearch.disabled = false;
    }

    function clearVisualSearchTarget() {
        currentVsearchTargetFile = null;
        currentVsearchTargetUrl = null;
        if (vsearchDropzoneEmpty) vsearchDropzoneEmpty.classList.remove('hidden');
        if (vsearchDropzonePreview) vsearchDropzonePreview.classList.add('hidden');
        if (vsearchImageFileInput) vsearchImageFileInput.value = '';
        if (btnExecSimilarSearch) btnExecSimilarSearch.disabled = true;
    }

    if (btnRemoveTargetImg) {
        btnRemoveTargetImg.addEventListener('click', (e) => {
            e.stopPropagation();
            clearVisualSearchTarget();
        });
    }

    if (vsearchImageDropzone) {
        vsearchImageDropzone.addEventListener('click', () => {
            if (!currentVsearchTargetFile && !currentVsearchTargetUrl && vsearchImageFileInput) {
                vsearchImageFileInput.click();
            }
        });

        vsearchImageDropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            vsearchImageDropzone.classList.add('dragover');
        });

        vsearchImageDropzone.addEventListener('dragleave', () => {
            vsearchImageDropzone.classList.remove('dragover');
        });

        vsearchImageDropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            vsearchImageDropzone.classList.remove('dragover');
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                setVisualSearchTargetFile(e.dataTransfer.files[0]);
            }
        });
    }

    if (vsearchImageFileInput) {
        vsearchImageFileInput.addEventListener('change', () => {
            if (vsearchImageFileInput.files && vsearchImageFileInput.files.length > 0) {
                setVisualSearchTargetFile(vsearchImageFileInput.files[0]);
            }
        });
    }

    // Global trigger for reverse search from chat
    window.triggerReverseImageSearchWithFile = (file) => {
        switchChatSubtab('search');
        setVisualSearchMode('image');
        setVisualSearchTargetFile(file);
        executeSimilarSearch();
    };

    // 5. Min Score Slider live badge
    if (vsearchMinScore && vsearchMinScoreVal) {
        vsearchMinScore.addEventListener('input', () => {
            vsearchMinScoreVal.textContent = `${vsearchMinScore.value}%`;
        });
    }

    // 6. Web Image Import to Tools Helper
    async function importWebImageToTool(item, targetTool) {
        if (!item || !item.url) return;
        showToast('⏳ Đang nạp ảnh từ web vào studio...', 'info');
        try {
            const res = await fetch('/api/search/web/import', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    url: item.url,
                    filename: item.filename
                })
            });
            const json = await res.json();
            if (json.status !== 'success') {
                throw new Error(json.message || 'Lỗi tải ảnh');
            }
            const data = json.data;

            if (targetTool === 'enhance') {
                switchAppTab('enhancer');
                const origImg = document.getElementById('origImg');
                const singleResultImg = document.getElementById('singleResultImg');
                if (origImg) origImg.src = data.local_url;
                if (singleResultImg) singleResultImg.src = data.local_url;
                window.currentActiveResultUrl = data.local_url;
                showToast(`⚡ Đã nạp ảnh vào Siêu Làm Nét: ${data.filename}! Bấm 'Nâng Cấp Độ Phân Giải'`);
            } else if (targetTool === 'bg_remover') {
                switchAppTab('bg_remover');
                const bgOrigImg = document.getElementById('bgOrigImg');
                const bgSingleResultImg = document.getElementById('bgSingleResultImg');
                if (bgOrigImg) bgOrigImg.src = data.local_url;
                if (bgSingleResultImg) bgSingleResultImg.src = data.local_url;
                showToast(`✂️ Đã nạp ảnh vào Tách Nền: ${data.filename}! Bấm 'Tách Nền'`);
            } else if (targetTool === 'generator') {
                switchAppTab('generator');
                if (typeof window.setGenMode === 'function') window.setGenMode('i2i');
                const btnModeI2I = document.getElementById('btnModeI2I');
                if (btnModeI2I) btnModeI2I.click();
                const genI2iThumb = document.getElementById('genI2iThumb');
                if (genI2iThumb) genI2iThumb.src = data.local_url;
                const genPrompt = document.getElementById('genPrompt');
                if (genPrompt) genPrompt.value = `cinematic lighting, ultra detailed, masterpiece of ${data.filename.replace(/[_-]/g, ' ')}`;
                showToast(`🎨 Đã nạp ảnh vào Image-to-Image!`);
            } else if (targetTool === 'chat') {
                switchChatSubtab('conv');
                const chatInputText = document.getElementById('chatInputText');
                if (chatInputText) {
                    chatInputText.value = `Hãy phân tích bố cục, bảng màu và ánh sáng của ảnh "${data.filename}"`;
                    chatInputText.focus();
                }
                showToast('💬 Đã nạp ảnh vào Chatbot!');
            } else if (targetTool === 'library') {
                showToast(`💾 Đã lưu vĩnh viễn ảnh vào Thư viện máy: ${data.filename}`);
                fetchVisualSearchStats();
            }
        } catch (err) {
            console.error('Import web image error:', err);
            showToast('Lỗi nạp ảnh từ web: ' + err.message, 'error');
        }
    }

    // 7. Rendering Results
    function renderVisualSearchSkeleton() {
        if (!vsearchResultsGrid) return;
        let skeletonHtml = '';
        for (let i = 0; i < 6; i++) {
            skeletonHtml += `
                <div class="vsearch-card" style="opacity: 0.6; pointer-events:none;">
                    <div class="vsearch-card-thumb-wrap" style="background: rgba(255,255,255,0.05); display:flex; align-items:center; justify-content:center;">
                        <i class="fa-solid fa-spinner fa-spin" style="font-size: 24px; color: var(--primary);"></i>
                    </div>
                    <div class="vsearch-card-info">
                        <div style="height: 12px; background: rgba(255,255,255,0.1); border-radius:4px; margin-bottom: 6px;"></div>
                        <div style="height: 10px; width: 60%; background: rgba(255,255,255,0.06); border-radius:4px;"></div>
                    </div>
                </div>
            `;
        }
        vsearchResultsGrid.innerHTML = skeletonHtml;
        if (vsearchSummaryText) vsearchSummaryText.textContent = 'Đang trích xuất vector CLIP & quét trên toàn cầu...';
    }

    function renderVisualSearchEmpty(message) {
        if (!vsearchResultsGrid) return;
        vsearchResultsGrid.innerHTML = `
            <div class="vsearch-empty-state">
                <i class="fa-solid fa-magnifying-glass vsearch-empty-icon"></i>
                <div class="vsearch-empty-title">Không tìm thấy hình ảnh phù hợp</div>
                <div class="vsearch-empty-desc">${escapeHtml(message || 'Không có hình ảnh nào đạt ngưỡng tương đồng. Hãy thử chọn phạm vi "Web Toàn Cầu", hạ thấp thanh trượt độ tương đồng hoặc nhập từ khóa mô tả khác.')}</div>
                <button type="button" class="btn-primary-sm" onclick="window.resetVsearchFilters()" style="margin: auto; display:inline-flex; align-items:center; gap:6px;">
                    <i class="fa-solid fa-arrows-rotate"></i> Xem Toàn Bộ Ảnh Web & Thư Viện
                </button>
            </div>
        `;
        if (vsearchSummaryText) vsearchSummaryText.textContent = 'Không có kết quả';
        if (vsearchBadgeCount) vsearchBadgeCount.textContent = '0 ảnh';
    }

    window.resetVsearchFilters = () => {
        if (vsearchMinScore) {
            vsearchMinScore.value = 15;
            if (vsearchMinScoreVal) vsearchMinScoreVal.textContent = '15%';
        }
        setSearchScope('all');
        executeKeywordSearch('dragon fantasy');
    };

    function renderVisualSearchResults(results, queryDesc, elapsed) {
        if (!vsearchResultsGrid) return;

        if (!results || results.length === 0) {
            renderVisualSearchEmpty();
            return;
        }

        if (vsearchSummaryText) {
            vsearchSummaryText.textContent = `Tìm thấy ${results.length} hình ảnh • ${queryDesc || ''} • Thời gian: ${elapsed || '0.04'}s`;
        }
        if (vsearchBadgeCount) {
            vsearchBadgeCount.textContent = `${results.length} ảnh`;
        }

        const cardsHtml = results.map(item => {
            const pct = parseFloat(item.match_percent) || 0;
            let badgeClass = 'badge-purple';
            if (pct >= 85) badgeClass = 'badge-emerald';
            else if (pct >= 70) badgeClass = 'badge-cyan';

            const dimStr = item.width ? `${item.width}x${item.height}` : '';
            const isWeb = !!item.is_web;
            const engine = item.engine || (isWeb ? 'Web' : 'Local');
            let engineBadgeClass = 'badge-web-bing';
            if (engine.includes('Wallhaven')) engineBadgeClass = 'badge-web-wallhaven';
            else if (engine.includes('Safebooru')) engineBadgeClass = 'badge-web-safebooru';
            else if (engine.includes('Wiki')) engineBadgeClass = 'badge-web-wiki';
            else if (engine.includes('Flickr')) engineBadgeClass = 'badge-web-flickr';
            else if (!isWeb) engineBadgeClass = 'badge-web-local';

            const sourceSite = item.source_site || (isWeb ? 'Web' : 'Thư viện máy');
            const charBadgeHtml = item.character_tag
                ? `<span class="vsearch-character-badge">${item.character_icon || '⚡'} ${escapeHtml(item.character_tag)}</span>`
                : '';

            return `
                <div class="vsearch-card" data-url="${escapeHtml(item.url)}" data-filename="${escapeHtml(item.filename)}" data-path="${escapeHtml(item.path || '')}" data-category="${escapeHtml(item.category || '')}" data-dim="${dimStr}" data-size="${item.size_kb || 0}" data-percent="${pct}" data-isweb="${isWeb}" data-source="${escapeHtml(sourceSite)}" data-engine="${escapeHtml(engine)}" data-sourceurl="${escapeHtml(item.source_url || '')}">
                    <div class="vsearch-card-thumb-wrap">
                        <img src="${escapeHtml(item.thumbnail || item.url)}" alt="${escapeHtml(item.filename)}" class="vsearch-card-thumb" loading="lazy" />
                        <span class="vsearch-match-badge ${badgeClass}">${pct}% Tương đồng</span>
                        ${charBadgeHtml}
                        <span class="badge-web-source ${engineBadgeClass}"><i class="fa-solid fa-globe"></i> ${escapeHtml(sourceSite)}</span>
                        <div class="vsearch-card-overlay">
                            <button type="button" class="vsearch-overlay-btn btn-card-view-full" title="Xem ảnh lớn & thông số">
                                <i class="fa-solid fa-eye"></i>
                            </button>
                            <button type="button" class="vsearch-overlay-btn btn-card-search-similar" title="Tìm ảnh tương tự ảnh này">
                                <i class="fa-solid fa-magnifying-glass-plus"></i>
                            </button>
                            <button type="button" class="vsearch-overlay-btn btn-card-send-enhance" title="Đưa vào Siêu Làm Nét (Upscale)">
                                <i class="fa-solid fa-wand-magic text-yellow"></i>
                            </button>
                            <button type="button" class="vsearch-overlay-btn btn-card-send-chat" title="Nạp vào Chat để bóc tách Prompt">
                                <i class="fa-solid fa-comments"></i>
                            </button>
                            <button type="button" class="vsearch-overlay-btn btn-card-send-gen" title="Chuyển sang Studio Tạo Ảnh">
                                <i class="fa-solid fa-wand-magic-sparkles"></i>
                            </button>
                            <a href="${escapeHtml(item.url)}" download="${escapeHtml(item.filename)}" class="vsearch-overlay-btn btn-card-download" title="Tải về máy">
                                <i class="fa-solid fa-download"></i>
                            </a>
                        </div>
                    </div>
                    <div class="vsearch-card-info">
                        <div class="vsearch-card-name" title="${escapeHtml(item.title || item.filename)}">${escapeHtml(item.title || item.filename)}</div>
                        <div class="vsearch-card-meta">
                            <span><i class="fa-solid fa-server"></i> ${escapeHtml(engine)}</span>
                            <span>${dimStr || (item.size_kb ? `${item.size_kb} KB` : '')}</span>
                        </div>
                    </div>
                </div>
            `;
        }).join('');

        vsearchResultsGrid.innerHTML = cardsHtml;

        // Wire Action Buttons in Cards
        vsearchResultsGrid.querySelectorAll('.vsearch-card').forEach(card => {
            const item = {
                url: card.dataset.url,
                filename: card.dataset.filename,
                path: card.dataset.path,
                category: card.dataset.category,
                dim: card.dataset.dim,
                size_kb: card.dataset.size,
                match_percent: card.dataset.percent,
                is_web: card.dataset.isweb === 'true',
                source_site: card.dataset.source,
                engine: card.dataset.engine,
                source_url: card.dataset.sourceurl
            };

            const btnView = card.querySelector('.btn-card-view-full');
            if (btnView) btnView.addEventListener('click', () => openLightbox(item));

            const thumb = card.querySelector('.vsearch-card-thumb');
            if (thumb) thumb.addEventListener('click', () => openLightbox(item));

            const btnSim = card.querySelector('.btn-card-search-similar');
            if (btnSim) {
                btnSim.addEventListener('click', () => {
                    setVisualSearchMode('image');
                    setVisualSearchTargetUrl(item.url, item.filename, item.dim, item.size_kb);
                    executeSimilarSearch();
                });
            }

            const btnEnhance = card.querySelector('.btn-card-send-enhance');
            if (btnEnhance) {
                btnEnhance.addEventListener('click', () => {
                    if (item.is_web) {
                        importWebImageToTool(item, 'enhance');
                    } else {
                        switchAppTab('enhancer');
                        const origImg = document.getElementById('origImg');
                        if (origImg) origImg.src = item.url;
                        window.currentActiveResultUrl = item.url;
                        showToast(`⚡ Đã nạp ảnh vào Siêu Làm Nét: ${item.filename}`);
                    }
                });
            }

            const btnChat = card.querySelector('.btn-card-send-chat');
            if (btnChat) {
                btnChat.addEventListener('click', () => {
                    if (item.is_web) {
                        importWebImageToTool(item, 'chat');
                    } else {
                        switchChatSubtab('conv');
                        if (chatInputText) {
                            chatInputText.value = `Hãy giải phẫu phong cách nghệ thuật, ánh sáng và tạo prompt tái tạo cho bức ảnh "${item.filename}"`;
                            chatInputText.focus();
                        }
                        showToast('💬 Đã nạp ảnh vào cuộc trò chuyện Chatbot!');
                    }
                });
            }

            const btnGen = card.querySelector('.btn-card-send-gen');
            if (btnGen) {
                btnGen.addEventListener('click', () => {
                    if (item.is_web) {
                        importWebImageToTool(item, 'generator');
                    } else {
                        switchAppTab('generator');
                        setGenMode('i2i');
                        if (genPrompt) genPrompt.value = `masterpiece, cinematic lighting, 8k, high details of ${item.filename.replace(/[_-]/g, ' ')}`;
                        showToast('🎨 Đã chuyển sang Studio Tạo Ảnh (Image-to-Image)!');
                    }
                });
            }
        });
    }

    // 8. Lightbox Modal
    function openLightbox(item) {
        if (!vsearchLightboxModal || !item) return;
        currentVsearchActiveItem = item;

        if (lightboxImage) lightboxImage.src = item.url;
        if (lightboxFilename) lightboxFilename.textContent = item.filename;
        if (lightboxCategory) lightboxCategory.textContent = item.source_site || item.engine || (item.category || 'Library');
        if (lightboxDimensions) lightboxDimensions.textContent = item.dim ? `${item.dim} px` : '--';
        if (lightboxFileSize) lightboxFileSize.textContent = item.size_kb ? `${item.size_kb} KB` : '--';

        if (lightboxSourceLink && lightboxSourceLinkRow) {
            if (item.source_url) {
                lightboxSourceLinkRow.classList.remove('hidden');
                lightboxSourceLink.href = item.source_url;
                lightboxSourceLink.textContent = item.source_site || 'Mở trang web';
            } else {
                lightboxSourceLinkRow.classList.add('hidden');
            }
        }

        if (lightboxMatchBadge) {
            lightboxMatchBadge.textContent = `${item.match_percent || 0}% Tương đồng`;
        }

        if (btnLightboxDownload) {
            btnLightboxDownload.href = item.url;
            btnLightboxDownload.download = item.filename;
        }

        vsearchLightboxModal.classList.remove('hidden');
    }
    window.openVisualSearchLightbox = openLightbox;

    function closeLightbox() {
        if (vsearchLightboxModal) vsearchLightboxModal.classList.add('hidden');
    }

    if (btnCloseLightbox) btnCloseLightbox.addEventListener('click', closeLightbox);
    if (vsearchLightboxBackdrop) vsearchLightboxBackdrop.addEventListener('click', closeLightbox);
    window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && vsearchLightboxModal && !vsearchLightboxModal.classList.contains('hidden')) {
            closeLightbox();
        }
    });

    if (btnLightboxSearchSimilar) {
        btnLightboxSearchSimilar.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                closeLightbox();
                switchChatSubtab('search');
                setVisualSearchMode('image');
                setVisualSearchTargetUrl(
                    currentVsearchActiveItem.url,
                    currentVsearchActiveItem.filename,
                    currentVsearchActiveItem.dim,
                    currentVsearchActiveItem.size_kb
                );
                executeSimilarSearch();
            }
        });
    }

    if (btnLightboxSendEnhance) {
        btnLightboxSendEnhance.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                closeLightbox();
                if (currentVsearchActiveItem.is_web) {
                    importWebImageToTool(currentVsearchActiveItem, 'enhance');
                } else {
                    switchAppTab('enhancer');
                    const origImg = document.getElementById('origImg');
                    if (origImg) origImg.src = currentVsearchActiveItem.url;
                    window.currentActiveResultUrl = currentVsearchActiveItem.url;
                    showToast(`⚡ Đã nạp ảnh vào Siêu Làm Nét: ${currentVsearchActiveItem.filename}`);
                }
            }
        });
    }

    if (btnLightboxSendBgRemover) {
        btnLightboxSendBgRemover.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                closeLightbox();
                if (currentVsearchActiveItem.is_web) {
                    importWebImageToTool(currentVsearchActiveItem, 'bg_remover');
                } else {
                    switchAppTab('bg_remover');
                    const bgOrigImg = document.getElementById('bgOrigImg');
                    if (bgOrigImg) bgOrigImg.src = currentVsearchActiveItem.url;
                    showToast(`✂️ Đã nạp ảnh vào Tách Nền: ${currentVsearchActiveItem.filename}`);
                }
            }
        });
    }

    if (btnLightboxSaveLibrary) {
        btnLightboxSaveLibrary.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                if (currentVsearchActiveItem.is_web) {
                    importWebImageToTool(currentVsearchActiveItem, 'library');
                } else {
                    showToast('Ảnh này đã có sẵn trong thư viện cục bộ!');
                }
            }
        });
    }

    if (btnLightboxSendChat) {
        btnLightboxSendChat.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                closeLightbox();
                if (currentVsearchActiveItem.is_web) {
                    importWebImageToTool(currentVsearchActiveItem, 'chat');
                } else {
                    switchChatSubtab('conv');
                    if (chatInputText) {
                        chatInputText.value = `Hãy giải phẫu phong cách nghệ thuật, bảng màu và viết prompt tái tạo cho ảnh ${currentVsearchActiveItem.filename}`;
                        chatInputText.focus();
                    }
                    showToast('💬 Đã nạp ảnh vào Chatbot!');
                }
            }
        });
    }

    if (btnLightboxSendGen) {
        btnLightboxSendGen.addEventListener('click', () => {
            if (currentVsearchActiveItem) {
                closeLightbox();
                if (currentVsearchActiveItem.is_web) {
                    importWebImageToTool(currentVsearchActiveItem, 'generator');
                } else {
                    switchAppTab('generator');
                    setGenMode('i2i');
                    if (genPrompt) genPrompt.value = `cinematic lighting, ultra detailed, masterpiece of ${currentVsearchActiveItem.filename.replace(/[_-]/g, ' ')}`;
                    showToast('🎨 Đã chuyển sang Studio Tạo Ảnh!');
                }
            }
        });
    }

    // 9. Re-index library
    async function triggerLibraryReindex() {
        showToast('🔄 Đang quét và lập chỉ mục CLIP cho toàn bộ thư viện...', 'info');
        try {
            const formData = new FormData();
            formData.append('force', 'true');
            const res = await fetch('/api/search/reindex', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            if (data.status === 'success') {
                showToast(`✅ Đã lập chỉ mục CLIP thành công cho ${data.info.total_indexed} hình ảnh (${data.info.elapsed_sec}s)!`);
                fetchVisualSearchStats();
                executeKeywordSearch();
            } else {
                throw new Error(data.message || 'Lỗi lập chỉ mục');
            }
        } catch (err) {
            showToast('Lỗi lập chỉ mục: ' + err.message, 'error');
        }
    }

    if (btnVsearchReindex) btnVsearchReindex.addEventListener('click', triggerLibraryReindex);
    if (btnSidebarReindex) btnSidebarReindex.addEventListener('click', triggerLibraryReindex);

    // 10. Fetch initial stats on page load
    async function fetchVisualSearchStats() {
        try {
            const res = await fetch('/api/search/stats');
            const data = await res.json();
            if (data.status === 'success' && data.stats) {
                const total = data.stats.total_indexed || 0;
                if (searchIndexedCount) searchIndexedCount.textContent = `${total} ảnh`;
                if (vsearchBadgeCount) vsearchBadgeCount.textContent = `${total} ảnh`;
                if (searchEngineStatusBadge) {
                    searchEngineStatusBadge.textContent = data.stats.cuda_available ? 'CLIP ViT-B/32 (GPU CUDA)' : 'CLIP ViT-B/32 (CPU)';
                }
            }
        } catch (e) {
            console.warn('Could not fetch visual search stats:', e);
        }
    }

    // Call stats on startup
    fetchVisualSearchStats();

    // ==========================================
    // 16. BACKGROUND REMOVER CLIENT LOGIC (RMBG-1.4)
    // ==========================================
    const bgRemoverDropZone = document.getElementById('bgRemoverDropZone');
    const bgRemoverFileInput = document.getElementById('bgRemoverFileInput');
    const bgRemoverDropPrompt = document.getElementById('bgRemoverDropPrompt');
    const bgRemoverPreviewWrapper = document.getElementById('bgRemoverPreviewWrapper');
    const bgRemoverThumb = document.getElementById('bgRemoverThumb');
    const bgRemoverFileName = document.getElementById('bgRemoverFileName');
    const bgRemoverFileDims = document.getElementById('bgRemoverFileDims');
    const btnRemoveBgRemoverFile = document.getElementById('btnRemoveBgRemoverFile');
    const bgRemoverFileCountBadge = document.getElementById('bgRemoverFileCountBadge');

    const bgRemoverFilesListWrapper = document.getElementById('bgRemoverFilesListWrapper');
    const bgRemoverFilesGrid = document.getElementById('bgRemoverFilesGrid');
    const bgRemoverSelectedCount = document.getElementById('bgRemoverSelectedCount');
    const btnClearBgRemoverFiles = document.getElementById('btnClearBgRemoverFiles');
    const btnAddMoreBgRemoverFiles = document.getElementById('btnAddMoreBgRemoverFiles');

    const btnReuseForBgRemover = document.getElementById('btnReuseForBgRemover');
    const btnRunBgRemove = document.getElementById('btnRunBgRemove');
    const btnBgRemoveText = document.getElementById('btnBgRemoveText');

    const bgRemoverStatusBadge = document.getElementById('bgRemoverStatusBadge');
    const bgRemoverViewToggles = document.getElementById('bgRemoverViewToggles');
    const bgToggleCompare = document.getElementById('bgToggleCompare');
    const bgToggleResultOnly = document.getElementById('bgToggleResultOnly');
    const bgToggleOriginal = document.getElementById('bgToggleOriginal');

    const bgRemoverEmptyState = document.getElementById('bgRemoverEmptyState');
    const bgRemoverProcessingState = document.getElementById('bgRemoverProcessingState');
    const bgRemoverCompareContainer = document.getElementById('bgRemoverCompareContainer');
    const bgResultOnlyContainer = document.getElementById('bgResultOnlyContainer');
    const bgRemoverResultFooter = document.getElementById('bgRemoverResultFooter');

    const bgOrigImg = document.getElementById('bgOrigImg');
    const bgResultImg = document.getElementById('bgResultImg');
    const bgSingleResultImg = document.getElementById('bgSingleResultImg');
    const bgBeforeWrapper = document.getElementById('bgBeforeWrapper');
    const bgCompareHandle = document.getElementById('bgCompareHandle');

    const bgMetaDims = document.getElementById('bgMetaDims');
    const bgMetaDuration = document.getElementById('bgMetaDuration');
    const bgMetaModel = document.getElementById('bgMetaModel');
    const bgMetaSize = document.getElementById('bgMetaSize');

    const btnDownloadBgPng = document.getElementById('btnDownloadBgPng');
    const btnDownloadBgJpg = document.getElementById('btnDownloadBgJpg');
    const btnSaveBgToDownloads = document.getElementById('btnSaveBgToDownloads');

    const bgBatchResultsContainer = document.getElementById('bgBatchResultsContainer');
    const bgBatchResultsGrid = document.getElementById('bgBatchResultsGrid');
    const bgBatchSuccessCount = document.getElementById('bgBatchSuccessCount');
    const btnDownloadBgZip = document.getElementById('btnDownloadBgZip');

    const bgCustomColorPicker = document.getElementById('bgCustomColorPicker');
    const bgCustomColorCode = document.getElementById('bgCustomColorCode');
    const btnApplyCustomColor = document.getElementById('btnApplyCustomColor');
    const bgFeatherEdge = document.getElementById('bgFeatherEdge');

    const bgModelSelect = document.getElementById('bgModelSelect');
    const bgCleanModeSelect = document.getElementById('bgCleanModeSelect');
    const bgSensitivitySlider = document.getElementById('bgSensitivitySlider');
    const bgSensitivityVal = document.getElementById('bgSensitivityVal');
    const bgDeFringe = document.getElementById('bgDeFringe');

    if (bgSensitivitySlider && bgSensitivityVal) {
        bgSensitivitySlider.addEventListener('input', (e) => {
            bgSensitivityVal.textContent = `${e.target.value}%`;
        });
    }

    let bgRemoverSelectedFiles = [];
    let currentBgResultData = null;
    let selectedRemoverBgColor = 'transparent';

    // Option cards selection
    const bgOptCards = document.querySelectorAll('.bg-opt-card');
    bgOptCards.forEach(card => {
        card.addEventListener('click', () => {
            bgOptCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
            const radio = card.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;
            selectedRemoverBgColor = card.dataset.color || 'transparent';
        });
    });

    if (bgCustomColorPicker && bgCustomColorCode) {
        bgCustomColorPicker.addEventListener('input', (e) => {
            bgCustomColorCode.textContent = e.target.value.toUpperCase();
        });
        if (btnApplyCustomColor) {
            btnApplyCustomColor.addEventListener('click', () => {
                selectedRemoverBgColor = bgCustomColorPicker.value;
                bgOptCards.forEach(c => c.classList.remove('active'));
                window.showToast(`🎨 Đã chọn màu phông: ${selectedRemoverBgColor.toUpperCase()}`);
            });
        }
    }

    // File handling
    function setBgRemoverFiles(files) {
        if (!files || files.length === 0) return;
        bgRemoverSelectedFiles = Array.from(files);
        updateBgRemoverUI();
    }

    function updateBgRemoverUI() {
        const count = bgRemoverSelectedFiles.length;
        if (count === 0) {
            bgRemoverPreviewWrapper.classList.add('hidden');
            bgRemoverDropPrompt.classList.remove('hidden');
            bgRemoverFilesListWrapper.classList.add('hidden');
            bgRemoverFileCountBadge.classList.add('hidden');
            btnRunBgRemove.disabled = true;
            btnBgRemoveText.textContent = 'Tách Nền Bằng AI';
            return;
        }

        btnRunBgRemove.disabled = false;
        bgRemoverFileCountBadge.classList.remove('hidden');
        bgRemoverFileCountBadge.textContent = `${count} ảnh`;

        if (count === 1) {
            const file = bgRemoverSelectedFiles[0];
            bgRemoverDropPrompt.classList.add('hidden');
            bgRemoverPreviewWrapper.classList.remove('hidden');
            bgRemoverFilesListWrapper.classList.add('hidden');
            bgRemoverFileName.textContent = file.name;

            const url = URL.createObjectURL(file);
            bgRemoverThumb.src = url;
            const imgTemp = new Image();
            imgTemp.onload = () => {
                const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
                bgRemoverFileDims.textContent = `${imgTemp.naturalWidth} x ${imgTemp.naturalHeight} · ${sizeMb} MB`;
            };
            imgTemp.src = url;
            btnBgRemoveText.textContent = 'Tách Nền Bằng AI (1 Ảnh)';
        } else {
            bgRemoverDropPrompt.classList.add('hidden');
            bgRemoverPreviewWrapper.classList.add('hidden');
            bgRemoverFilesListWrapper.classList.remove('hidden');
            bgRemoverSelectedCount.textContent = count;
            btnBgRemoveText.textContent = `Tách Nền Hàng Loạt (${count} Ảnh)`;

            bgRemoverFilesGrid.innerHTML = '';
            bgRemoverSelectedFiles.forEach((file, idx) => {
                const card = document.createElement('div');
                card.className = 'batch-file-card';
                const url = URL.createObjectURL(file);
                card.innerHTML = `
                    <button type="button" class="btn-remove-batch-item" data-index="${idx}" title="Xóa ảnh này">
                        <i class="fa-solid fa-xmark"></i>
                    </button>
                    <img src="${url}" class="batch-file-thumb" alt="thumbnail">
                    <div class="batch-file-name" title="${file.name}">${file.name}</div>
                    <div class="batch-file-meta">
                        <span>#${idx + 1}</span>
                        <span>${(file.size / 1024).toFixed(0)} KB</span>
                    </div>
                `;
                card.querySelector('.btn-remove-batch-item').addEventListener('click', (e) => {
                    e.stopPropagation();
                    bgRemoverSelectedFiles.splice(idx, 1);
                    updateBgRemoverUI();
                });
                bgRemoverFilesGrid.appendChild(card);
            });
        }
    }

    if (bgRemoverDropZone && bgRemoverFileInput) {
        bgRemoverDropZone.addEventListener('click', (e) => {
            if (e.target.closest('.btn-remove-file') || e.target.closest('.btn-remove-batch-item') || e.target.closest('.btn-add-more-files') || e.target.closest('.btn-clear-batch')) return;
            bgRemoverFileInput.click();
        });
        bgRemoverFileInput.addEventListener('change', () => {
            if (bgRemoverFileInput.files.length > 0) {
                setBgRemoverFiles(bgRemoverFileInput.files);
            }
        });

        bgRemoverDropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            bgRemoverDropZone.classList.add('drag-active');
        });
        bgRemoverDropZone.addEventListener('dragleave', () => {
            bgRemoverDropZone.classList.remove('drag-active');
        });
        bgRemoverDropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            bgRemoverDropZone.classList.remove('drag-active');
            if (e.dataTransfer.files.length > 0) {
                setBgRemoverFiles(e.dataTransfer.files);
            }
        });
    }

    if (btnRemoveBgRemoverFile) {
        btnRemoveBgRemoverFile.addEventListener('click', (e) => {
            e.stopPropagation();
            bgRemoverSelectedFiles = [];
            bgRemoverFileInput.value = '';
            updateBgRemoverUI();
        });
    }

    if (btnClearBgRemoverFiles) {
        btnClearBgRemoverFiles.addEventListener('click', () => {
            bgRemoverSelectedFiles = [];
            bgRemoverFileInput.value = '';
            updateBgRemoverUI();
        });
    }

    if (btnAddMoreBgRemoverFiles) {
        btnAddMoreBgRemoverFiles.addEventListener('click', () => {
            const tempInput = document.createElement('input');
            tempInput.type = 'file';
            tempInput.multiple = true;
            tempInput.accept = 'image/png, image/jpeg, image/webp, image/bmp';
            tempInput.onchange = () => {
                if (tempInput.files.length > 0) {
                    bgRemoverSelectedFiles = bgRemoverSelectedFiles.concat(Array.from(tempInput.files));
                    updateBgRemoverUI();
                }
            };
            tempInput.click();
        });
    }

    // Reuse from previous tab
    if (btnReuseForBgRemover) {
        btnReuseForBgRemover.addEventListener('click', () => {
            if (window.currentActiveResultUrl) {
                fetch(window.currentActiveResultUrl)
                    .then(res => res.blob())
                    .then(blob => {
                        const file = new File([blob], "last_processed_image.png", { type: blob.type || "image/png" });
                        setBgRemoverFiles([file]);
                        window.showToast("🔄 Đã lấy ảnh vừa xử lý vào tab Xóa Nền!");
                    })
                    .catch(() => window.showToast("⚠️ Chưa có ảnh nào vừa xử lý!"));
            } else {
                window.showToast("⚠️ Hãy xử lý một ảnh trước để sử dụng tính năng này!");
            }
        });
    }

    // Sample buttons
    document.querySelectorAll('.bg-sample-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const sampleType = btn.dataset.sample;
            let sampleUrl = '/static/samples/sample_portrait_lowres.jpg';
            let name = 'sample_portrait.jpg';
            if (sampleType === 'dog') {
                sampleUrl = '/uploads/input_2de8d37ea0.png';
                name = 'sample_dog_sticker.png';
            }
            fetch(sampleUrl)
                .then(r => r.blob())
                .then(b => {
                    const file = new File([b], name, { type: b.type || 'image/jpeg' });
                    setBgRemoverFiles([file]);
                    window.showToast(`📸 Đã nạp ảnh ${btn.textContent.trim()}!`);
                });
        });
    });

    // Run Background Removal
    if (btnRunBgRemove) {
        btnRunBgRemove.addEventListener('click', async () => {
            if (bgRemoverSelectedFiles.length === 0) return;

            btnRunBgRemove.disabled = true;
            bgRemoverEmptyState.classList.add('hidden');
            bgRemoverCompareContainer.classList.add('hidden');
            bgResultOnlyContainer.classList.add('hidden');
            bgRemoverResultFooter.classList.add('hidden');
            bgBatchResultsContainer.classList.add('hidden');
            bgRemoverViewToggles.classList.add('hidden');

            bgRemoverProcessingState.classList.remove('hidden');
            bgRemoverStatusBadge.textContent = 'Đang xử lý AI...';
            bgRemoverStatusBadge.className = 'preview-badge badge-processing';

            const modelVal = bgModelSelect ? bgModelSelect.value : 'rmbg-1.4';
            const cleanModeVal = bgCleanModeSelect ? bgCleanModeSelect.value : 'deep_clean';
            const sensitivityVal = bgSensitivitySlider ? (parseFloat(bgSensitivitySlider.value) / 100.0) : 0.5;
            const deFringeVal = bgDeFringe && bgDeFringe.checked ? 'true' : 'false';

            const formData = new FormData();
            bgRemoverSelectedFiles.forEach(file => {
                formData.append('images', file);
            });
            formData.append('model_name', modelVal);
            formData.append('clean_mode', cleanModeVal);
            formData.append('sensitivity', sensitivityVal);
            formData.append('de_fringe', deFringeVal);
            formData.append('bg_color', selectedRemoverBgColor);
            formData.append('feather', bgFeatherEdge && bgFeatherEdge.checked ? 'true' : 'false');

            try {
                const response = await fetch('/api/remove-background', {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                bgRemoverProcessingState.classList.add('hidden');

                if (result.status === 'success') {
                    bgRemoverStatusBadge.textContent = 'Hoàn tất';
                    bgRemoverStatusBadge.className = 'preview-badge badge-success';
                    window.showToast('✨ Tách nền hoàn tất!');

                    if (result.batch) {
                        // Batch view
                        bgBatchResultsContainer.classList.remove('hidden');
                        bgBatchSuccessCount.textContent = result.count;
                        if (btnDownloadBgZip) {
                            const zipUrl = result.download_url || `/api/download/${result.zip_filename}`;
                            btnDownloadBgZip.href = zipUrl;
                            btnDownloadBgZip.setAttribute('download', result.zip_filename || 'ClarityAI_Batch_NoBG.zip');
                            btnDownloadBgZip.onclick = async () => {
                                try {
                                    const fd = new FormData();
                                    fd.append('filename', result.zip_filename);
                                    await fetch('/api/save-to-downloads', { method: 'POST', body: fd });
                                } catch (_) {}
                                window.showToast(`📦 Đang tải file ZIP chung và lưu vào Downloads: ${result.zip_filename}`);
                            };
                        }

                        // Setup "Lưu Tất Cả Vào Downloads" button
                        const btnSaveBatchBgToDownloads = document.getElementById('btnSaveBatchBgToDownloads');
                        if (btnSaveBatchBgToDownloads) {
                            btnSaveBatchBgToDownloads.onclick = async () => {
                                btnSaveBatchBgToDownloads.disabled = true;
                                const oldHtml = btnSaveBatchBgToDownloads.innerHTML;
                                btnSaveBatchBgToDownloads.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang lưu...';

                                try {
                                    const res = await fetch('/api/save-batch-bg-to-downloads', {
                                        method: 'POST',
                                        headers: { 'Content-Type': 'application/json' },
                                        body: JSON.stringify({
                                            items: result.results.map(r => ({
                                                filename: r.filename,
                                                original_filename: r.original_filename
                                            }))
                                        })
                                    });
                                    const json = await res.json();
                                    if (json.status === 'success') {
                                        window.showToast(`💾 ${json.message || 'Đã lưu tất cả ảnh vào Downloads!'}`);

                                        // Also trigger browser downloads for each image file
                                        result.results.forEach((item, idx) => {
                                            setTimeout(() => {
                                                const base = item.original_filename ? (item.original_filename.substring(0, item.original_filename.lastIndexOf('.')) || item.original_filename) : `image_${idx + 1}`;
                                                const name = `ClarityAI_${base}_nobg.png`;
                                                const a = document.createElement('a');
                                                a.href = `/api/download/${item.filename}?name=${encodeURIComponent(name)}`;
                                                a.download = name;
                                                document.body.appendChild(a);
                                                a.click();
                                                document.body.removeChild(a);
                                            }, idx * 250);
                                        });
                                    } else {
                                        window.showToast(`⚠️ Lỗi: ${json.message || 'Không thể lưu vào Downloads'}`);
                                    }
                                } catch (err) {
                                    window.showToast(`❌ Lỗi mạng: ${err.message}`);
                                } finally {
                                    btnSaveBatchBgToDownloads.disabled = false;
                                    btnSaveBatchBgToDownloads.innerHTML = oldHtml;
                                }
                            };
                        }

                        bgBatchResultsGrid.innerHTML = '';
                        result.results.forEach(item => {
                            const baseName = item.original_filename ? (item.original_filename.substring(0, item.original_filename.lastIndexOf('.')) || item.original_filename) : 'image';
                            const cleanPngName = `ClarityAI_${baseName}_nobg.png`;
                            const cardDownloadUrl = `/api/download/${item.filename}?name=${encodeURIComponent(cleanPngName)}`;

                            const card = document.createElement('div');
                            card.className = 'batch-result-card';
                            card.innerHTML = `
                                <div class="batch-result-img-box checkerboard-bg">
                                    <img src="${item.result_url}" alt="result" class="batch-result-img">
                                </div>
                                <div class="batch-result-info">
                                    <div class="batch-result-filename" title="${item.original_filename}">${item.original_filename}</div>
                                    <div class="batch-result-dims"><i class="fa-solid fa-check"></i> ${item.stats.duration_sec}s · PNG Trong Suốt</div>
                                    <div class="batch-result-bottom" style="width: 100%; margin-top: 6px;">
                                        <a href="${cardDownloadUrl}" download="${cleanPngName}" class="btn-card-download-png" title="Tải ảnh PNG và lưu trực tiếp vào Downloads">
                                            <i class="fa-solid fa-download"></i> Tải PNG (Downloads)
                                        </a>
                                    </div>
                                </div>
                            `;

                            // Add click listener for individual save & download feedback
                            const dlLink = card.querySelector('.btn-card-download-png');
                            if (dlLink) {
                                dlLink.onclick = async () => {
                                    try {
                                        const fd = new FormData();
                                        fd.append('filename', item.filename);
                                        fd.append('custom_name', cleanPngName);
                                        await fetch('/api/save-to-downloads', { method: 'POST', body: fd });
                                    } catch (_) {}
                                    window.showToast(`💾 Đã lưu và tải ảnh PNG: ${cleanPngName}`);
                                };
                            }

                            bgBatchResultsGrid.appendChild(card);
                        });
                    } else {
                        // Single file view
                        currentBgResultData = result.data;
                        window.currentActiveResultUrl = result.data.result_url;

                        bgRemoverViewToggles.classList.remove('hidden');
                        bgRemoverCompareContainer.classList.remove('hidden');
                        bgRemoverResultFooter.classList.remove('hidden');

                        bgOrigImg.src = result.data.original_url;
                        bgResultImg.src = result.data.result_url;
                        bgSingleResultImg.src = result.data.result_url;

                        // Reset slider
                        bgBeforeWrapper.style.width = '50%';
                        bgCompareHandle.style.left = '50%';

                        // Metadata
                        bgMetaDims.textContent = `${result.data.stats.final_width} x ${result.data.stats.final_height}`;
                        bgMetaDuration.textContent = `${result.data.stats.duration_sec}s`;
                        bgMetaModel.textContent = result.data.stats.model_name || 'RMBG-1.4 AI';
                        bgMetaSize.textContent = `${result.data.file_sizes.result_kb} KB`;

                        const singleBase = result.data.original_filename ? (result.data.original_filename.substring(0, result.data.original_filename.lastIndexOf('.')) || result.data.original_filename) : 'image';
                        const singlePngName = `ClarityAI_${singleBase}_nobg.png`;
                        const singleJpgName = `ClarityAI_${singleBase}_nobg.jpg`;

                        btnDownloadBgPng.href = `/api/download/${result.data.filename}?name=${encodeURIComponent(singlePngName)}`;
                        btnDownloadBgPng.setAttribute('download', singlePngName);
                        btnDownloadBgPng.onclick = async () => {
                            try {
                                const fd = new FormData();
                                fd.append('filename', result.data.filename);
                                fd.append('custom_name', singlePngName);
                                await fetch('/api/save-to-downloads', { method: 'POST', body: fd });
                            } catch (_) {}
                            window.showToast(`💾 Đã lưu và tải ảnh PNG: ${singlePngName}`);
                        };

                        btnDownloadBgJpg.href = result.data.download_jpg_url || `/api/download-jpg/${result.data.filename}`;
                        btnDownloadBgJpg.setAttribute('download', singleJpgName);

                        // Save to downloads
                        if (btnSaveBgToDownloads) {
                            btnSaveBgToDownloads.onclick = () => {
                                const fd = new FormData();
                                fd.append('filename', result.data.filename);
                                fd.append('custom_name', singlePngName);
                                fetch('/api/save-to-downloads', { method: 'POST', body: fd })
                                    .then(r => r.json())
                                    .then(res => {
                                        if (res.status === 'success') {
                                            window.showToast(`💾 Đã lưu vào Downloads: ${res.saved_name || res.filename}`);
                                        } else {
                                            window.showToast(`⚠️ Lỗi: ${res.message}`);
                                        }
                                    });
                            };
                        }
                    }
                } else {
                    bgRemoverStatusBadge.textContent = 'Lỗi xử lý';
                    bgRemoverStatusBadge.className = 'preview-badge badge-error';
                    bgRemoverEmptyState.classList.remove('hidden');
                    window.showToast(`❌ Lỗi: ${result.message || 'Không thể tách nền'}`);
                }
            } catch (err) {
                bgRemoverProcessingState.classList.add('hidden');
                bgRemoverEmptyState.classList.remove('hidden');
                bgRemoverStatusBadge.textContent = 'Lỗi kết nối';
                bgRemoverStatusBadge.className = 'preview-badge badge-error';
                window.showToast(`❌ Lỗi mạng: ${err.message}`);
            } finally {
                btnRunBgRemove.disabled = false;
            }
        });
    }

    // Comparison slider logic for Background Remover
    if (bgRemoverCompareContainer && bgBeforeWrapper && bgCompareHandle) {
        let isDraggingBgSlider = false;

        const updateBgSliderPos = (clientX) => {
            const rect = bgRemoverCompareContainer.getBoundingClientRect();
            let pos = ((clientX - rect.left) / rect.width) * 100;
            pos = Math.max(0, Math.min(100, pos));
            bgBeforeWrapper.style.width = `${pos}%`;
            bgCompareHandle.style.left = `${pos}%`;
        };

        bgCompareHandle.addEventListener('mousedown', () => { isDraggingBgSlider = true; });
        window.addEventListener('mouseup', () => { isDraggingBgSlider = false; });
        window.addEventListener('mousemove', (e) => {
            if (isDraggingBgSlider) updateBgSliderPos(e.clientX);
        });

        // Touch support
        bgCompareHandle.addEventListener('touchstart', () => { isDraggingBgSlider = true; });
        window.addEventListener('touchend', () => { isDraggingBgSlider = false; });
        window.addEventListener('touchmove', (e) => {
            if (isDraggingBgSlider && e.touches[0]) updateBgSliderPos(e.touches[0].clientX);
        });

        // Click on container to jump slider
        bgRemoverCompareContainer.addEventListener('click', (e) => {
            updateBgSliderPos(e.clientX);
        });
    }

    // View toggles (Compare vs Result Only vs Original)
    if (bgToggleCompare && bgToggleResultOnly && bgToggleOriginal) {
        bgToggleCompare.addEventListener('click', () => {
            bgToggleCompare.classList.add('active');
            bgToggleResultOnly.classList.remove('active');
            bgToggleOriginal.classList.remove('active');
            bgRemoverCompareContainer.classList.remove('hidden');
            bgResultOnlyContainer.classList.add('hidden');
            bgBeforeWrapper.style.width = '50%';
            bgCompareHandle.style.left = '50%';
        });

        bgToggleResultOnly.addEventListener('click', () => {
            bgToggleResultOnly.classList.add('active');
            bgToggleCompare.classList.remove('active');
            bgToggleOriginal.classList.remove('active');
            bgRemoverCompareContainer.classList.add('hidden');
            bgResultOnlyContainer.classList.remove('hidden');
        });

        bgToggleOriginal.addEventListener('click', () => {
            bgToggleOriginal.classList.add('active');
            bgToggleCompare.classList.remove('active');
            bgToggleResultOnly.classList.remove('active');
            bgRemoverCompareContainer.classList.remove('hidden');
            bgResultOnlyContainer.classList.add('hidden');
            bgBeforeWrapper.style.width = '100%';
            bgCompareHandle.style.left = '100%';
        });
    }

    // ==========================================
    // 16. IMAGE FORMAT CONVERTER CLIENT LOGIC
    // ==========================================
    const converterDropZone = document.getElementById('converterDropZone');
    const converterFileInput = document.getElementById('converterFileInput');
    const converterDropPrompt = document.getElementById('converterDropPrompt');
    const converterFileCountBadge = document.getElementById('converterFileCountBadge');

    const converterSinglePreviewWrapper = document.getElementById('converterSinglePreviewWrapper');
    const converterSingleThumb = document.getElementById('converterSingleThumb');
    const converterSingleFileName = document.getElementById('converterSingleFileName');
    const converterSingleFileMeta = document.getElementById('converterSingleFileMeta');
    const btnRemoveConverterSingle = document.getElementById('btnRemoveConverterSingle');

    const converterBatchListWrapper = document.getElementById('converterBatchListWrapper');
    const converterBatchSelectedCount = document.getElementById('converterBatchSelectedCount');
    const btnClearConverterFiles = document.getElementById('btnClearConverterFiles');
    const converterBatchFilesGrid = document.getElementById('converterBatchFilesGrid');
    const btnAddMoreConverterFiles = document.getElementById('btnAddMoreConverterFiles');

    const btnSampleConverterPng = document.getElementById('btnSampleConverterPng');
    const btnSampleConverterJpg = document.getElementById('btnSampleConverterJpg');
    const btnSampleConverterWebp = document.getElementById('btnSampleConverterWebp');

    const converterFormatCardsGrid = document.getElementById('converterFormatCardsGrid');
    const btnQualityLossless = document.getElementById('btnQualityLossless');
    const btnQualityHigh = document.getElementById('btnQualityHigh');
    const converterBgColorGroup = document.getElementById('converterBgColorGroup');
    const btnConverterBgWhite = document.getElementById('btnConverterBgWhite');
    const btnConverterBgBlack = document.getElementById('btnConverterBgBlack');
    const converterCustomColor = document.getElementById('converterCustomColor');
    const btnRunConvert = document.getElementById('btnRunConvert');

    const converterStatusBadge = document.getElementById('converterStatusBadge');
    const converterEmptyState = document.getElementById('converterEmptyState');
    const converterProcessingState = document.getElementById('converterProcessingState');
    const converterProcessingTitle = document.getElementById('converterProcessingTitle');
    const converterProcessingSub = document.getElementById('converterProcessingSub');

    const converterSingleResult = document.getElementById('converterSingleResult');
    const converterResultImg = document.getElementById('converterResultImg');
    const converterMetaName = document.getElementById('converterMetaName');
    const converterMetaDims = document.getElementById('converterMetaDims');
    const converterMetaSize = document.getElementById('converterMetaSize');
    const converterMetaTime = document.getElementById('converterMetaTime');
    const btnDownloadConvertedSingle = document.getElementById('btnDownloadConvertedSingle');
    const btnSaveConvertedSingleDownloads = document.getElementById('btnSaveConvertedSingleDownloads');

    const converterBatchResultsContainer = document.getElementById('converterBatchResultsContainer');
    const converterBatchSuccessCount = document.getElementById('converterBatchSuccessCount');
    const btnDownloadConverterZip = document.getElementById('btnDownloadConverterZip');
    const btnSaveBatchConverterToDownloads = document.getElementById('btnSaveBatchConverterToDownloads');
    const converterBatchResultsGrid = document.getElementById('converterBatchResultsGrid');

    let converterFiles = [];
    let selectedTargetFormat = 'png';
    let selectedQualityMode = 'lossless';
    let converterSelectedBgColor = 'white';

    // Format selection click handler
    if (converterFormatCardsGrid) {
        const cards = converterFormatCardsGrid.querySelectorAll('.format-card');
        cards.forEach(card => {
            card.addEventListener('click', () => {
                cards.forEach(c => c.classList.remove('active'));
                card.classList.add('active');
                const radio = card.querySelector('input[type="radio"]');
                if (radio) radio.checked = true;
                selectedTargetFormat = card.dataset.fmt || 'png';

                // Show background color picker if target format has no alpha support
                if (['jpg', 'bmp', 'pdf'].includes(selectedTargetFormat)) {
                    if (converterBgColorGroup) converterBgColorGroup.classList.remove('hidden');
                } else {
                    if (converterBgColorGroup) converterBgColorGroup.classList.add('hidden');
                }
            });
        });
    }

    // Quality buttons
    if (btnQualityLossless && btnQualityHigh) {
        btnQualityLossless.addEventListener('click', () => {
            btnQualityLossless.classList.add('active');
            btnQualityHigh.classList.remove('active');
            selectedQualityMode = 'lossless';
        });
        btnQualityHigh.addEventListener('click', () => {
            btnQualityHigh.classList.add('active');
            btnQualityLossless.classList.remove('active');
            selectedQualityMode = 'high';
        });
    }

    // Background color presets for non-alpha formats
    if (btnConverterBgWhite && btnConverterBgBlack && converterCustomColor) {
        btnConverterBgWhite.addEventListener('click', () => {
            btnConverterBgWhite.classList.add('active');
            btnConverterBgBlack.classList.remove('active');
            converterSelectedBgColor = 'white';
        });
        btnConverterBgBlack.addEventListener('click', () => {
            btnConverterBgBlack.classList.add('active');
            btnConverterBgWhite.classList.remove('active');
            converterSelectedBgColor = 'black';
        });
        converterCustomColor.addEventListener('input', (e) => {
            btnConverterBgWhite.classList.remove('active');
            btnConverterBgBlack.classList.remove('active');
            converterSelectedBgColor = e.target.value;
        });
    }

    // Helper: update file upload views
    function updateConverterFilesUI() {
        if (!converterFiles || converterFiles.length === 0) {
            if (converterDropPrompt) converterDropPrompt.classList.remove('hidden');
            if (converterSinglePreviewWrapper) converterSinglePreviewWrapper.classList.add('hidden');
            if (converterBatchListWrapper) converterBatchListWrapper.classList.add('hidden');
            if (converterFileCountBadge) converterFileCountBadge.classList.add('hidden');
            return;
        }

        if (converterFiles.length === 1) {
            // Single file
            if (converterDropPrompt) converterDropPrompt.classList.add('hidden');
            if (converterBatchListWrapper) converterBatchListWrapper.classList.add('hidden');
            if (converterSinglePreviewWrapper) converterSinglePreviewWrapper.classList.remove('hidden');
            if (converterFileCountBadge) {
                converterFileCountBadge.classList.remove('hidden');
                converterFileCountBadge.textContent = '1 ảnh';
            }

            const f = converterFiles[0];
            if (converterSingleFileName) converterSingleFileName.textContent = f.name;
            const sizeKb = Math.round(f.size / 1024);
            const sizeStr = sizeKb > 1024 ? `${(sizeKb / 1024).toFixed(2)} MB` : `${sizeKb} KB`;

            const r = new FileReader();
            r.onload = (e) => {
                if (converterSingleThumb) converterSingleThumb.src = e.target.result;
                const tempImg = new Image();
                tempImg.onload = () => {
                    if (converterSingleFileMeta) converterSingleFileMeta.textContent = `${tempImg.naturalWidth} x ${tempImg.naturalHeight} · ${sizeStr}`;
                };
                tempImg.src = e.target.result;
            };
            r.readAsDataURL(f);
        } else {
            // Multi-file batch
            if (converterDropPrompt) converterDropPrompt.classList.add('hidden');
            if (converterSinglePreviewWrapper) converterSinglePreviewWrapper.classList.add('hidden');
            if (converterBatchListWrapper) converterBatchListWrapper.classList.remove('hidden');
            if (converterFileCountBadge) {
                converterFileCountBadge.classList.remove('hidden');
                converterFileCountBadge.textContent = `${converterFiles.length} ảnh`;
            }
            if (converterBatchSelectedCount) converterBatchSelectedCount.textContent = converterFiles.length;

            renderConverterBatchGrid();
        }
    }

    function renderConverterBatchGrid() {
        if (!converterBatchFilesGrid) return;
        converterBatchFilesGrid.innerHTML = '';

        converterFiles.forEach((file, idx) => {
            const card = document.createElement('div');
            card.className = 'batch-file-card';
            const sizeKb = Math.round(file.size / 1024);
            const sizeStr = sizeKb > 1024 ? `${(sizeKb / 1024).toFixed(1)} MB` : `${sizeKb} KB`;

            card.innerHTML = `
                <div class="batch-file-thumb-box">
                    <img src="" alt="${file.name}" class="batch-file-thumb" id="convThumb_${idx}">
                    <button type="button" class="btn-remove-batch-item" title="Xóa ảnh này" data-idx="${idx}">
                        <i class="fa-solid fa-xmark"></i>
                    </button>
                </div>
                <div class="batch-file-info">
                    <div class="batch-file-name" title="${file.name}">${file.name}</div>
                    <div class="batch-file-meta">#${idx + 1} · ${sizeStr}</div>
                </div>
            `;

            const imgEl = card.querySelector(`#convThumb_${idx}`);
            const fr = new FileReader();
            fr.onload = (ev) => { if (imgEl) imgEl.src = ev.target.result; };
            fr.readAsDataURL(file);

            const btnRemove = card.querySelector('.btn-remove-batch-item');
            btnRemove.addEventListener('click', (e) => {
                e.stopPropagation();
                converterFiles.splice(idx, 1);
                updateConverterFilesUI();
            });

            converterBatchFilesGrid.appendChild(card);
        });
    }

    function handleConverterFiles(newFiles) {
        if (!newFiles || newFiles.length === 0) return;
        const valid = Array.from(newFiles).filter(f => f.type.startsWith('image/') || f.name.match(/\.(png|jpe?g|webp|bmp|tiff?|ico|pdf|avif|gif)$/i));
        if (valid.length === 0) {
            window.showToast('⚠️ Vui lòng chọn tệp ảnh hợp lệ');
            return;
        }

        if (converterFiles.length === 0) {
            converterFiles = valid;
        } else {
            converterFiles = converterFiles.concat(valid);
        }
        updateConverterFilesUI();
    }

    // Dropzone events
    if (converterDropZone && converterFileInput) {
        converterDropZone.addEventListener('click', (e) => {
            if (e.target.closest('#btnRemoveConverterSingle')) return;
            converterFileInput.click();
        });

        converterFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleConverterFiles(e.target.files);
            }
        });

        ['dragenter', 'dragover'].forEach(name => {
            converterDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                e.stopPropagation();
                converterDropZone.classList.add('drag-active');
            });
        });

        ['dragleave', 'drop'].forEach(name => {
            converterDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                e.stopPropagation();
                converterDropZone.classList.remove('drag-active');
            });
        });

        converterDropZone.addEventListener('drop', (e) => {
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleConverterFiles(e.dataTransfer.files);
            }
        });
    }

    if (btnRemoveConverterSingle) {
        btnRemoveConverterSingle.addEventListener('click', (e) => {
            e.stopPropagation();
            converterFiles = [];
            if (converterFileInput) converterFileInput.value = '';
            updateConverterFilesUI();
        });
    }

    if (btnClearConverterFiles) {
        btnClearConverterFiles.addEventListener('click', () => {
            converterFiles = [];
            if (converterFileInput) converterFileInput.value = '';
            updateConverterFilesUI();
        });
    }

    if (btnAddMoreConverterFiles && converterFileInput) {
        btnAddMoreConverterFiles.addEventListener('click', () => {
            converterFileInput.click();
        });
    }

    // Sample loading helper
    async function loadConverterSample(url, defaultName) {
        try {
            window.showToast('📥 Đang tải ảnh mẫu...');
            const r = await fetch(url);
            const blob = await r.blob();
            const f = new File([blob], defaultName, { type: blob.type });
            converterFiles = [f];
            updateConverterFilesUI();
            window.showToast(`✨ Đã nạp ảnh mẫu: ${defaultName}`);
        } catch (err) {
            window.showToast(`❌ Lỗi tải ảnh mẫu: ${err.message}`);
        }
    }

    if (btnSampleConverterPng) {
        btnSampleConverterPng.addEventListener('click', () => {
            loadConverterSample('/static/samples/sample_anime_lowres.jpg', 'sample_anime_art.jpg');
        });
    }
    if (btnSampleConverterJpg) {
        btnSampleConverterJpg.addEventListener('click', () => {
            loadConverterSample('/static/samples/sample_portrait_lowres.jpg', 'sample_portrait_hd.jpg');
        });
    }
    if (btnSampleConverterWebp) {
        btnSampleConverterWebp.addEventListener('click', () => {
            loadConverterSample('/static/samples/sample_anime_lowres.jpg', 'sample_sticker.png');
        });
    }

    // Run Conversion Action
    if (btnRunConvert) {
        btnRunConvert.addEventListener('click', async () => {
            if (!converterFiles || converterFiles.length === 0) {
                window.showToast('⚠️ Vui lòng chọn hoặc kéo thả ít nhất 1 ảnh để chuyển đổi!');
                return;
            }

            btnRunConvert.disabled = true;
            const originalBtnHtml = btnRunConvert.innerHTML;
            btnRunConvert.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang Chuyển Đổi Định Dạng...';

            // Show processing UI
            if (converterEmptyState) converterEmptyState.classList.add('hidden');
            if (converterSingleResult) converterSingleResult.classList.add('hidden');
            if (converterBatchResultsContainer) converterBatchResultsContainer.classList.add('hidden');
            if (converterProcessingState) converterProcessingState.classList.remove('hidden');
            if (converterStatusBadge) {
                converterStatusBadge.textContent = 'Đang xử lý';
                converterStatusBadge.className = 'preview-badge badge-processing';
            }

            const fd = new FormData();
            fd.append('target_format', selectedTargetFormat);
            fd.append('quality_mode', selectedQualityMode);
            fd.append('bg_color', converterSelectedBgColor);

            converterFiles.forEach(f => {
                fd.append('images', f);
            });

            try {
                const res = await fetch('/api/convert-format', {
                    method: 'POST',
                    body: fd
                });
                const result = await res.json();

                if (converterProcessingState) converterProcessingState.classList.add('hidden');

                if (result.status === 'success') {
                    if (converterStatusBadge) {
                        converterStatusBadge.textContent = 'Hoàn tất';
                        converterStatusBadge.className = 'preview-badge badge-success';
                    }
                    window.showToast(`🎉 Chuyển đổi thành công sang ${result.target_format || selectedTargetFormat.toUpperCase()}!`);

                    if (result.batch) {
                        // Multi-image batch result
                        if (converterBatchResultsContainer) converterBatchResultsContainer.classList.remove('hidden');
                        if (converterBatchSuccessCount) converterBatchSuccessCount.textContent = result.count;

                        // Setup ZIP download button
                        if (btnDownloadConverterZip) {
                            const zipUrl = result.download_url || `/api/download/${result.zip_filename}`;
                            btnDownloadConverterZip.href = zipUrl;
                            btnDownloadConverterZip.setAttribute('download', result.zip_filename || `Converted_${selectedTargetFormat.toUpperCase()}.zip`);
                            btnDownloadConverterZip.onclick = async () => {
                                try {
                                    const sfd = new FormData();
                                    sfd.append('filename', result.zip_filename);
                                    await fetch('/api/save-to-downloads', { method: 'POST', body: sfd });
                                } catch (_) {}
                                window.showToast(`📦 Đang tải file ZIP chung và lưu vào Downloads: ${result.zip_filename}`);
                            };
                        }

                        // Setup Save All to Downloads button
                        if (btnSaveBatchConverterToDownloads) {
                            btnSaveBatchConverterToDownloads.onclick = async () => {
                                btnSaveBatchConverterToDownloads.disabled = true;
                                const oldHtml = btnSaveBatchConverterToDownloads.innerHTML;
                                btnSaveBatchConverterToDownloads.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang lưu...';

                                try {
                                    const saveRes = await fetch('/api/save-batch-convert-to-downloads', {
                                        method: 'POST',
                                        headers: { 'Content-Type': 'application/json' },
                                        body: JSON.stringify({
                                            items: result.results.map(r => ({
                                                filename: r.filename,
                                                clean_filename: r.clean_filename,
                                                original_filename: r.original_filename
                                            }))
                                        })
                                    });
                                    const saveJson = await saveRes.json();
                                    if (saveJson.status === 'success') {
                                        window.showToast(`💾 ${saveJson.message || 'Đã lưu tất cả ảnh vào Downloads!'}`);

                                        // Trigger browser downloads with stagger
                                        result.results.forEach((item, idx) => {
                                            setTimeout(() => {
                                                const a = document.createElement('a');
                                                a.href = `/api/download/${item.filename}?name=${encodeURIComponent(item.clean_filename)}`;
                                                a.download = item.clean_filename;
                                                document.body.appendChild(a);
                                                a.click();
                                                document.body.removeChild(a);
                                            }, idx * 250);
                                        });
                                    } else {
                                        window.showToast(`⚠️ Lỗi: ${saveJson.message || 'Không thể lưu vào Downloads'}`);
                                    }
                                } catch (err) {
                                    window.showToast(`❌ Lỗi mạng: ${err.message}`);
                                } finally {
                                    btnSaveBatchConverterToDownloads.disabled = false;
                                    btnSaveBatchConverterToDownloads.innerHTML = oldHtml;
                                }
                            };
                        }

                        // Populate batch grid
                        if (converterBatchResultsGrid) {
                            converterBatchResultsGrid.innerHTML = '';
                            result.results.forEach(item => {
                                const card = document.createElement('div');
                                card.className = 'batch-result-card';
                                const cardDlUrl = `/api/download/${item.filename}?name=${encodeURIComponent(item.clean_filename)}`;

                                card.innerHTML = `
                                    <div class="batch-result-img-box checkerboard-bg">
                                        <img src="${item.result_url}" alt="result" class="batch-result-img">
                                    </div>
                                    <div class="batch-result-info">
                                        <div class="batch-result-filename" title="${item.clean_filename}">${item.clean_filename}</div>
                                        <div class="batch-result-dims">
                                            <i class="fa-solid fa-check"></i> ${item.stats.new_size_kb} KB (${item.stats.percent_diff > 0 ? '+' : ''}${item.stats.percent_diff}%) · ${item.stats.duration_sec}s
                                        </div>
                                        <div class="batch-result-bottom" style="width: 100%; margin-top: 6px;">
                                            <a href="${cardDlUrl}" download="${item.clean_filename}" class="btn-card-download-png" title="Tải ảnh và lưu vào Downloads">
                                                <i class="fa-solid fa-download"></i> Tải Về (Downloads)
                                            </a>
                                        </div>
                                    </div>
                                `;

                                const dlLink = card.querySelector('.btn-card-download-png');
                                if (dlLink) {
                                    dlLink.onclick = async () => {
                                        try {
                                            const sfd = new FormData();
                                            sfd.append('filename', item.filename);
                                            sfd.append('custom_name', item.clean_filename);
                                            await fetch('/api/save-to-downloads', { method: 'POST', body: sfd });
                                        } catch (_) {}
                                        window.showToast(`💾 Đã lưu và tải ảnh: ${item.clean_filename}`);
                                    };
                                }

                                converterBatchResultsGrid.appendChild(card);
                            });
                        }
                    } else {
                        // Single file result
                        if (converterSingleResult) converterSingleResult.classList.remove('hidden');

                        const d = result.data;
                        if (converterResultImg) converterResultImg.src = d.result_url;
                        if (converterMetaName) converterMetaName.textContent = d.clean_filename;
                        if (converterMetaDims) converterMetaDims.textContent = `${d.stats.new_width} x ${d.stats.new_height}`;
                        if (converterMetaSize) {
                            converterMetaSize.textContent = `${d.stats.orig_size_kb} KB → ${d.stats.new_size_kb} KB (${d.stats.percent_diff > 0 ? '+' : ''}${d.stats.percent_diff}%)`;
                        }
                        if (converterMetaTime) converterMetaTime.textContent = `${d.stats.duration_sec}s`;

                        // Single download link
                        if (btnDownloadConvertedSingle) {
                            const singleDlUrl = `/api/download/${d.filename}?name=${encodeURIComponent(d.clean_filename)}`;
                            btnDownloadConvertedSingle.href = singleDlUrl;
                            btnDownloadConvertedSingle.setAttribute('download', d.clean_filename);
                            btnDownloadConvertedSingle.innerHTML = `<i class="fa-solid fa-download"></i> Tải Ảnh (${d.clean_filename})`;
                            btnDownloadConvertedSingle.onclick = async () => {
                                try {
                                    const sfd = new FormData();
                                    sfd.append('filename', d.filename);
                                    sfd.append('custom_name', d.clean_filename);
                                    await fetch('/api/save-to-downloads', { method: 'POST', body: sfd });
                                } catch (_) {}
                                window.showToast(`💾 Đã lưu và tải ảnh: ${d.clean_filename}`);
                            };
                        }

                        // Single save to Downloads button
                        if (btnSaveConvertedSingleDownloads) {
                            btnSaveConvertedSingleDownloads.onclick = async () => {
                                try {
                                    const sfd = new FormData();
                                    sfd.append('filename', d.filename);
                                    sfd.append('custom_name', d.clean_filename);
                                    const r = await fetch('/api/save-to-downloads', { method: 'POST', body: sfd });
                                    const j = await r.json();
                                    if (j.status === 'success') {
                                        window.showToast(`💾 ${j.message || 'Đã lưu vào thư mục Downloads!'}`);
                                    } else {
                                        window.showToast(`⚠️ ${j.message}`);
                                    }
                                } catch (e) {
                                    window.showToast(`❌ Lỗi lưu tệp: ${e.message}`);
                                }
                            };
                        }
                    }
                } else {
                    if (converterStatusBadge) {
                        converterStatusBadge.textContent = 'Lỗi xử lý';
                        converterStatusBadge.className = 'preview-badge badge-error';
                    }
                    if (converterEmptyState) converterEmptyState.classList.remove('hidden');
                    window.showToast(`❌ Lỗi: ${result.message || 'Không thể chuyển đổi định dạng'}`);
                }
            } catch (err) {
                if (converterProcessingState) converterProcessingState.classList.add('hidden');
                if (converterEmptyState) converterEmptyState.classList.remove('hidden');
                if (converterStatusBadge) {
                    converterStatusBadge.textContent = 'Lỗi kết nối';
                    converterStatusBadge.className = 'preview-badge badge-error';
                }
                window.showToast(`❌ Lỗi mạng: ${err.message}`);
            } finally {
                btnRunConvert.disabled = false;
                btnRunConvert.innerHTML = originalBtnHtml;
            }
        });
    }

    // =========================================================================
    // 17. IMAGE COORDINATE SYSTEM & POINT INSPECTOR LOGIC
    // =========================================================================
    function initCoordinateInspector() {
        const dropZone = document.getElementById('coordDropZone');
        const fileInput = document.getElementById('coordFileInput');
        const dropPrompt = document.getElementById('coordDropPrompt');
        const previewWrapper = document.getElementById('coordPreviewWrapper');
        const thumb = document.getElementById('coordThumb');
        const fileNameEl = document.getElementById('coordFileName');
        const fileDimsEl = document.getElementById('coordFileDims');
        const btnRemoveImg = document.getElementById('btnRemoveCoordImg');
        const fileBadge = document.getElementById('coordFileBadge');

        // Presets & Reuse
        const btnSampleFrame = document.getElementById('btnSampleCoordFrame');
        const btnEmptySampleFrame = document.getElementById('btnEmptySampleFrame');
        const btnSamplePortrait = document.getElementById('btnSampleCoordPortrait');
        const btnSampleAnime = document.getElementById('btnSampleCoordAnime');
        const btnReuseLast = document.getElementById('btnCoordReuseLast');

        // Settings
        const originSelect = document.getElementById('coordOriginSelect');
        const unitSelect = document.getElementById('coordUnitSelect');
        const chkShowAxes = document.getElementById('chkCoordShowAxes');
        const chkShowRulers = document.getElementById('chkCoordShowRulers');
        const chkShowCrosshair = document.getElementById('chkCoordShowCrosshair');
        const chkShowGrid = document.getElementById('chkCoordShowGrid');
        const chkShowLoupe = document.getElementById('chkCoordShowLoupe');
        const chkConnectPoints = document.getElementById('chkCoordConnectPoints');

        // Points list & Measurement
        const pointsTableBody = document.getElementById('coordPointsTableBody');
        const emptyPointsRow = document.getElementById('coordEmptyPointsRow');
        const pointCountEl = document.getElementById('coordPointCount');
        const btnClearPoints = document.getElementById('btnClearCoordPoints');
        const btnUndoPoints = document.getElementById('btnUndoCoordPoint');
        const btnUndoTop = document.getElementById('btnCoordUndoTop');
        const statsCard = document.getElementById('coordStatsCard');
        const statDistance = document.getElementById('coordStatDistance');
        const statBBox = document.getElementById('coordStatBBox');

        // Export buttons
        const btnCopyText = document.getElementById('btnCopyCoordText');
        const btnCopyJson = document.getElementById('btnCopyCoordJson');
        const btnExportCsv = document.getElementById('btnExportCoordCsv');
        const btnDownloadAnnotated = document.getElementById('btnDownloadAnnotatedImg');

        // Viewport & Canvases
        const emptyState = document.getElementById('coordEmptyState');
        const workspace = document.getElementById('coordCanvasWorkspace');
        const surface = document.getElementById('coordSurface');
        const imageCanvas = document.getElementById('coordImageCanvas');
        const overlayCanvas = document.getElementById('coordOverlayCanvas');
        const rulerXCanvas = document.getElementById('coordRulerXCanvas');
        const rulerYCanvas = document.getElementById('coordRulerYCanvas');
        const originBox = document.getElementById('coordOriginBox');

        // Floating cursor & loupe
        const floatingTooltip = document.getElementById('coordFloatingTooltip');
        const tooltipCoordsText = document.getElementById('tooltipCoordsText');
        const pixelLoupe = document.getElementById('coordPixelLoupe');
        const loupeCanvas = document.getElementById('coordLoupeCanvas');
        const loupeInfoText = document.getElementById('loupeInfoText');

        // HUD elements
        const hudX = document.getElementById('hudCoordX');
        const hudY = document.getElementById('hudCoordY');
        const hudColorSwatch = document.getElementById('hudColorSwatch');
        const hudColorHex = document.getElementById('hudColorHex');
        const hudColorRgb = document.getElementById('hudColorRgb');
        const hudImgDims = document.getElementById('hudImgDims');
        const zoomBadge = document.getElementById('coordZoomLevelBadge');
        const bottomStatus = document.getElementById('coordBottomStatus');

        // Zoom controls
        const btnZoomIn = document.getElementById('btnCoordZoomIn');
        const btnZoomOut = document.getElementById('btnCoordZoomOut');
        const btnZoom100 = document.getElementById('btnCoordZoom100');
        const btnZoomFit = document.getElementById('btnCoordZoomFit');
        const btnResetView = document.getElementById('btnCoordResetView');

        if (!surface || !imageCanvas || !overlayCanvas) return;

        // Contexts
        const imgCtx = imageCanvas.getContext('2d');
        const overlayCtx = overlayCanvas.getContext('2d');
        const rulerXCtx = rulerXCanvas ? rulerXCanvas.getContext('2d') : null;
        const rulerYCtx = rulerYCanvas ? rulerYCanvas.getContext('2d') : null;
        const loupeCtx = loupeCanvas ? loupeCanvas.getContext('2d') : null;

        // Offscreen canvas for fast pixel sampling
        const offscreenCanvas = document.createElement('canvas');
        const offscreenCtx = offscreenCanvas.getContext('2d', { willReadFrequently: true });

        // State variables
        let currentImg = null;
        let origWidth = 0;
        let origHeight = 0;
        let currentFileName = 'image.png';

        let zoom = 1.0;
        let panX = 0;
        let panY = 0;
        let isPanning = false;
        let panStartX = 0;
        let panStartY = 0;
        let isSpacePressed = false;

        let points = []; // [{ id, ix, iy, hex, rgb, formattedX, formattedY }]
        let nextPointId = 1;
        let mouseImagePos = null; // { ix, iy, screenX, screenY, inside }

        // Helper: Format coordinate according to origin and unit
        function calculateCoordinates(ix, iy) {
            const origin = originSelect ? originSelect.value : 'top-left';
            const unit = unitSelect ? unitSelect.value : 'pixel';

            let rawX = ix;
            let rawY = iy;

            if (origin === 'bottom-left') {
                rawX = ix;
                rawY = origHeight - iy;
            } else if (origin === 'center') {
                rawX = ix - (origWidth / 2);
                rawY = (origHeight / 2) - iy;
            }

            let formattedX = '';
            let formattedY = '';
            let numX = rawX;
            let numY = rawY;

            if (unit === 'pixel') {
                const rx = Math.round(rawX);
                const ry = Math.round(rawY);
                formattedX = `${rx} px`;
                formattedY = `${ry} px`;
                numX = rx;
                numY = ry;
            } else if (unit === 'normalized') {
                let nx = ix / origWidth;
                let ny = iy / origHeight;
                if (origin === 'bottom-left') ny = 1 - ny;
                if (origin === 'center') {
                    nx = (ix - (origWidth / 2)) / origWidth;
                    ny = ((origHeight / 2) - iy) / origHeight;
                }
                formattedX = nx.toFixed(4);
                formattedY = ny.toFixed(4);
                numX = parseFloat(formattedX);
                numY = parseFloat(formattedY);
            } else if (unit === 'percent') {
                let px = (ix / origWidth) * 100;
                let py = (iy / origHeight) * 100;
                if (origin === 'bottom-left') py = 100 - py;
                if (origin === 'center') {
                    px = ((ix - (origWidth / 2)) / origWidth) * 100;
                    py = (((origHeight / 2) - iy) / origHeight) * 100;
                }
                formattedX = `${px.toFixed(1)}%`;
                formattedY = `${py.toFixed(1)}%`;
                numX = parseFloat(px.toFixed(1));
                numY = parseFloat(py.toFixed(1));
            }

            return { rawX, rawY, formattedX, formattedY, numX, numY };
        }

        // Helper: Sample pixel color
        function getPixelColor(ix, iy) {
            const clx = Math.max(0, Math.min(origWidth - 1, Math.floor(ix)));
            const cly = Math.max(0, Math.min(origHeight - 1, Math.floor(iy)));
            try {
                const p = offscreenCtx.getImageData(clx, cly, 1, 1).data;
                const r = p[0], g = p[1], b = p[2], a = p[3];
                const hex = `#${((1 << 24) + (r << 16) + (g << 8) + b).toString(16).slice(1)}`;
                const rgb = `rgb(${r}, ${g}, ${b})`;
                return { r, g, b, a, hex, rgb };
            } catch (_) {
                return { r: 0, g: 0, b: 0, a: 255, hex: '#000000', rgb: 'rgb(0,0,0)' };
            }
        }

        // Load image into workspace
        function loadCoordImage(source, name = 'image.png') {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.onload = () => {
                currentImg = img;
                origWidth = img.naturalWidth || img.width;
                origHeight = img.naturalHeight || img.height;
                currentFileName = name;

                // Sync offscreen canvas for color picking & export
                offscreenCanvas.width = origWidth;
                offscreenCanvas.height = origHeight;
                offscreenCtx.drawImage(img, 0, 0);

                // Update Left Sidebar Preview
                if (thumb) thumb.src = source;
                if (fileNameEl) fileNameEl.textContent = name;
                if (fileDimsEl) fileDimsEl.textContent = `${origWidth} x ${origHeight} px`;
                if (dropPrompt) dropPrompt.classList.add('hidden');
                if (previewWrapper) previewWrapper.classList.remove('hidden');
                if (fileBadge) {
                    fileBadge.textContent = '1 ảnh';
                    fileBadge.classList.remove('hidden');
                }

                // Show workspace
                if (emptyState) emptyState.classList.add('hidden');
                if (workspace) workspace.classList.remove('hidden');
                if (hudImgDims) hudImgDims.textContent = `Kích thước: ${origWidth} x ${origHeight} px`;

                // Reset points
                points = [];
                nextPointId = 1;
                updatePointsTable();

                // Initial Fit
                fitToWorkspace();
                if (bottomStatus) bottomStatus.textContent = `Đã nạp: ${name} (${origWidth} x ${origHeight} px) · Di chuột để xem tọa độ`;
                window.showToast(`🎯 Đã nạp ảnh thành công: ${origWidth} x ${origHeight} px`);
            };
            img.onerror = () => {
                window.showToast('❌ Không thể tải hình ảnh. Vui lòng thử lại!');
            };
            img.src = source;
        }

        // Fit image nicely into surface viewport
        function fitToWorkspace() {
            if (!currentImg) return;
            const sW = surface.clientWidth || 800;
            const sH = surface.clientHeight || 580;
            const pad = 60;
            const availW = Math.max(100, sW - pad);
            const availH = Math.max(100, sH - pad);

            const scaleX = availW / origWidth;
            const scaleY = availH / origHeight;
            zoom = Math.min(1.0, Math.min(scaleX, scaleY));
            if (zoom <= 0) zoom = 0.5;

            // Center image in surface
            panX = Math.round((sW - origWidth * zoom) / 2);
            panY = Math.round((sH - origHeight * zoom) / 2);

            redrawAll();
        }

        window.coordInspectorRefit = () => {
            if (currentImg) {
                fitToWorkspace();
            }
        };

        // Redraw base image, overlay, rulers
        function redrawAll() {
            if (!currentImg) return;

            // Base Image Canvas
            imageCanvas.width = origWidth;
            imageCanvas.height = origHeight;
            imgCtx.clearRect(0, 0, origWidth, origHeight);
            imgCtx.drawImage(currentImg, 0, 0);

            imageCanvas.style.transform = `translate(${panX}px, ${panY}px) scale(${zoom})`;

            drawOverlay();
            drawRulers();

            if (zoomBadge) zoomBadge.textContent = `${Math.round(zoom * 100)}%`;
        }

        // Draw overlay elements: Grid, Axes, Crosshair, Pins, Lines
        function drawOverlay() {
            if (!currentImg) return;

            const sW = surface.clientWidth || 800;
            const sH = surface.clientHeight || 580;
            const dpr = window.devicePixelRatio || 1;

            const targetW = Math.round(sW * dpr);
            const targetH = Math.round(sH * dpr);
            if (overlayCanvas.width !== targetW || overlayCanvas.height !== targetH) {
                overlayCanvas.width = targetW;
                overlayCanvas.height = targetH;
                overlayCanvas.style.width = `${sW}px`;
                overlayCanvas.style.height = `${sH}px`;
            }

            // CRITICAL FIX: Reset transform and completely wipe canvas buffer to eliminate ghosting / smearing
            overlayCtx.save();
            overlayCtx.setTransform(1, 0, 0, 1, 0, 0);
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
            overlayCtx.restore();

            overlayCtx.save();
            overlayCtx.scale(dpr, dpr);

            const x0 = panX;
            const y0 = panY;
            const ws = origWidth * zoom;
            const hs = origHeight * zoom;
            const x1 = x0 + ws;
            const y1 = y0 + hs;

            // 1. GRID
            if (chkShowGrid && chkShowGrid.checked) {
                overlayCtx.save();
                overlayCtx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
                overlayCtx.lineWidth = 1;
                overlayCtx.setLineDash([4, 4]);

                const stepPx = Math.max(20, Math.round(50 * zoom));
                for (let x = x0; x <= x1; x += stepPx) {
                    const rx = Math.round(x) + 0.5;
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(rx, y0);
                    overlayCtx.lineTo(rx, y1);
                    overlayCtx.stroke();
                }
                for (let y = y0; y <= y1; y += stepPx) {
                    const ry = Math.round(y) + 0.5;
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, ry);
                    overlayCtx.lineTo(x1, ry);
                    overlayCtx.stroke();
                }
                overlayCtx.restore();
            }

            // 2. CONNECTED LINES
            if (chkConnectPoints && chkConnectPoints.checked && points.length >= 2) {
                overlayCtx.save();
                overlayCtx.strokeStyle = '#06b6d4';
                overlayCtx.lineWidth = 1.5;
                overlayCtx.setLineDash([6, 3]);
                overlayCtx.beginPath();

                for (let i = 0; i < points.length; i++) {
                    const sx = points[i].ix * zoom + panX;
                    const sy = points[i].iy * zoom + panY;
                    if (i === 0) overlayCtx.moveTo(sx, sy);
                    else overlayCtx.lineTo(sx, sy);
                }
                overlayCtx.stroke();
                overlayCtx.restore();

                // Draw distance label on segments
                overlayCtx.save();
                overlayCtx.font = 'bold 11px Outfit, sans-serif';
                for (let i = 1; i < points.length; i++) {
                    const p1 = points[i - 1];
                    const p2 = points[i];
                    const sx1 = p1.ix * zoom + panX;
                    const sy1 = p1.iy * zoom + panY;
                    const sx2 = p2.ix * zoom + panX;
                    const sy2 = p2.iy * zoom + panY;
                    const midX = (sx1 + sx2) / 2;
                    const midY = (sy1 + sy2) / 2;

                    const dist = Math.round(Math.hypot(p2.ix - p1.ix, p2.iy - p1.iy));
                    const text = `${dist} px`;
                    const tW = overlayCtx.measureText(text).width;

                    overlayCtx.fillStyle = 'rgba(15, 23, 42, 0.85)';
                    overlayCtx.fillRect(midX - tW / 2 - 4, midY - 9, tW + 8, 18);
                    overlayCtx.strokeStyle = '#06b6d4';
                    overlayCtx.lineWidth = 1;
                    overlayCtx.strokeRect(midX - tW / 2 - 4, midY - 9, tW + 8, 18);

                    overlayCtx.fillStyle = '#38bdf8';
                    overlayCtx.textAlign = 'center';
                    overlayCtx.textBaseline = 'middle';
                    overlayCtx.fillText(text, midX, midY);
                }
                overlayCtx.restore();
            }

            // 3. PINNED POINTS
            points.forEach((pt, idx) => {
                const sx = pt.ix * zoom + panX;
                const sy = pt.iy * zoom + panY;
                const isLast = (idx === points.length - 1);

                overlayCtx.save();
                // Outer subtle glow
                overlayCtx.shadowColor = isLast ? 'rgba(239, 68, 68, 0.7)' : 'rgba(239, 68, 68, 0.35)';
                overlayCtx.shadowBlur = isLast ? 6 : 3;

                // Red circle
                overlayCtx.beginPath();
                overlayCtx.arc(sx, sy, 11, 0, Math.PI * 2);
                overlayCtx.fillStyle = '#ef4444';
                overlayCtx.fill();

                // White ring
                overlayCtx.lineWidth = 2;
                overlayCtx.strokeStyle = '#ffffff';
                overlayCtx.stroke();

                // Center dot
                overlayCtx.shadowBlur = 0;
                overlayCtx.beginPath();
                overlayCtx.arc(sx, sy, 2, 0, Math.PI * 2);
                overlayCtx.fillStyle = '#ffffff';
                overlayCtx.fill();

                // Point ID text
                overlayCtx.fillStyle = '#ffffff';
                overlayCtx.font = 'bold 10px Outfit, sans-serif';
                overlayCtx.textAlign = 'center';
                overlayCtx.textBaseline = 'middle';
                overlayCtx.fillText(`${pt.id}`, sx, sy);

                // Coordinate label pill next to pin
                const label = `(${pt.formattedX}, ${pt.formattedY})`;
                overlayCtx.font = 'bold 10.5px monospace';
                const lW = overlayCtx.measureText(label).width;
                const badgeX = sx + 14;
                const badgeY = sy - 9;

                overlayCtx.fillStyle = 'rgba(15, 23, 42, 0.9)';
                overlayCtx.beginPath();
                if (overlayCtx.roundRect) {
                    overlayCtx.roundRect(badgeX, badgeY, lW + 8, 18, 4);
                } else {
                    overlayCtx.rect(badgeX, badgeY, lW + 8, 18);
                }
                overlayCtx.fill();
                overlayCtx.strokeStyle = isLast ? '#ef4444' : 'rgba(239, 68, 68, 0.6)';
                overlayCtx.lineWidth = 1;
                overlayCtx.stroke();

                overlayCtx.fillStyle = '#f87171';
                overlayCtx.textAlign = 'left';
                overlayCtx.textBaseline = 'middle';
                overlayCtx.fillText(label, badgeX + 4, badgeY + 9);

                overlayCtx.restore();
            });

            // 4. CROSSHAIR (Laser lines) - Crisp 1px dashed lines without antialiasing blur
            if (chkShowCrosshair && chkShowCrosshair.checked && mouseImagePos && mouseImagePos.inside) {
                const cx = Math.floor(mouseImagePos.ix * zoom + panX) + 0.5;
                const cy = Math.floor(mouseImagePos.iy * zoom + panY) + 0.5;

                overlayCtx.save();
                overlayCtx.strokeStyle = '#ef4444';
                overlayCtx.lineWidth = 1;
                overlayCtx.setLineDash([5, 4]);

                // Horizontal crosshair line
                overlayCtx.beginPath();
                overlayCtx.moveTo(Math.floor(x0), cy);
                overlayCtx.lineTo(Math.floor(x1), cy);
                overlayCtx.stroke();

                // Vertical crosshair line
                overlayCtx.beginPath();
                overlayCtx.moveTo(cx, Math.floor(y0));
                overlayCtx.lineTo(cx, Math.floor(y1));
                overlayCtx.stroke();

                // Center target ring (sharp cyan ring)
                overlayCtx.setLineDash([]);
                overlayCtx.beginPath();
                overlayCtx.arc(cx, cy, 6, 0, Math.PI * 2);
                overlayCtx.strokeStyle = '#38bdf8';
                overlayCtx.lineWidth = 1.5;
                overlayCtx.stroke();

                overlayCtx.restore();
            }

            // 5. COORDINATE AXES (O-x-y) EXACTLY MATCHING USER DRAWING
            if (chkShowAxes && chkShowAxes.checked) {
                const origin = originSelect ? originSelect.value : 'top-left';
                overlayCtx.save();
                overlayCtx.strokeStyle = '#ef4444';
                overlayCtx.fillStyle = '#ef4444';
                overlayCtx.lineWidth = 2.5;
                overlayCtx.shadowColor = 'rgba(239, 68, 68, 0.35)';
                overlayCtx.shadowBlur = 3;

                if (origin === 'top-left') {
                    // Top horizontal X-axis line extending right
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y0);
                    overlayCtx.lineTo(x1 + 30, y0);
                    overlayCtx.stroke();

                    // Arrow on X axis
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x1 + 30, y0);
                    overlayCtx.lineTo(x1 + 18, y0 - 6);
                    overlayCtx.lineTo(x1 + 18, y0 + 6);
                    overlayCtx.closePath();
                    overlayCtx.fill();

                    // Label 'x'
                    overlayCtx.font = 'italic bold 20px Outfit, sans-serif';
                    overlayCtx.textAlign = 'left';
                    overlayCtx.textBaseline = 'middle';
                    overlayCtx.fillText('x', x1 + 36, y0 + 2);

                    // Left vertical Y-axis line extending down
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y0);
                    overlayCtx.lineTo(x0, y1 + 30);
                    overlayCtx.stroke();

                    // Arrow on Y axis
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y1 + 30);
                    overlayCtx.lineTo(x0 - 6, y1 + 18);
                    overlayCtx.lineTo(x0 + 6, y1 + 18);
                    overlayCtx.closePath();
                    overlayCtx.fill();

                    // Label 'y'
                    overlayCtx.fillText('y', x0 - 18, y1 + 34);

                    // Origin 'O' corner badge
                    overlayCtx.beginPath();
                    overlayCtx.arc(x0, y0, 13, 0, Math.PI * 2);
                    overlayCtx.fillStyle = '#ef4444';
                    overlayCtx.fill();
                    overlayCtx.strokeStyle = '#ffffff';
                    overlayCtx.lineWidth = 2;
                    overlayCtx.stroke();

                    overlayCtx.font = 'bold 12px Outfit, sans-serif';
                    overlayCtx.fillStyle = '#ffffff';
                    overlayCtx.textAlign = 'center';
                    overlayCtx.textBaseline = 'middle';
                    overlayCtx.fillText('O', x0, y0);

                } else if (origin === 'bottom-left') {
                    // Bottom horizontal X-axis
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y1);
                    overlayCtx.lineTo(x1 + 30, y1);
                    overlayCtx.stroke();

                    // Arrow on X
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x1 + 30, y1);
                    overlayCtx.lineTo(x1 + 18, y1 - 6);
                    overlayCtx.lineTo(x1 + 18, y1 + 6);
                    overlayCtx.closePath();
                    overlayCtx.fill();
                    overlayCtx.font = 'italic bold 20px Outfit, sans-serif';
                    overlayCtx.fillText('x', x1 + 36, y1);

                    // Vertical Y-axis extending up
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y1);
                    overlayCtx.lineTo(x0, y0 - 30);
                    overlayCtx.stroke();

                    // Arrow on Y
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0, y0 - 30);
                    overlayCtx.lineTo(x0 - 6, y0 - 18);
                    overlayCtx.lineTo(x0 + 6, y0 - 18);
                    overlayCtx.closePath();
                    overlayCtx.fill();
                    overlayCtx.fillText('y', x0 - 18, y0 - 28);

                    // Origin O at bottom-left
                    overlayCtx.beginPath();
                    overlayCtx.arc(x0, y1, 13, 0, Math.PI * 2);
                    overlayCtx.fillStyle = '#ef4444';
                    overlayCtx.fill();
                    overlayCtx.strokeStyle = '#ffffff';
                    overlayCtx.lineWidth = 2;
                    overlayCtx.stroke();
                    overlayCtx.font = 'bold 12px Outfit, sans-serif';
                    overlayCtx.fillStyle = '#ffffff';
                    overlayCtx.textAlign = 'center';
                    overlayCtx.textBaseline = 'middle';
                    overlayCtx.fillText('O', x0, y1);

                } else if (origin === 'center') {
                    const midX = x0 + ws / 2;
                    const midY = y0 + hs / 2;

                    // Horizontal axis
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x0 - 25, midY);
                    overlayCtx.lineTo(x1 + 25, midY);
                    overlayCtx.stroke();

                    // Arrow on X
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(x1 + 25, midY);
                    overlayCtx.lineTo(x1 + 15, midY - 6);
                    overlayCtx.lineTo(x1 + 15, midY + 6);
                    overlayCtx.closePath();
                    overlayCtx.fill();
                    overlayCtx.font = 'italic bold 18px Outfit, sans-serif';
                    overlayCtx.fillText('+x', x1 + 30, midY);
                    overlayCtx.fillText('-x', x0 - 45, midY);

                    // Vertical axis
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(midX, y0 - 25);
                    overlayCtx.lineTo(midX, y1 + 25);
                    overlayCtx.stroke();

                    // Arrow on Y
                    overlayCtx.beginPath();
                    overlayCtx.moveTo(midX, y0 - 25);
                    overlayCtx.lineTo(midX - 6, y0 - 15);
                    overlayCtx.lineTo(midX + 6, y0 - 15);
                    overlayCtx.closePath();
                    overlayCtx.fill();
                    overlayCtx.fillText('+y', midX + 8, y0 - 20);
                    overlayCtx.fillText('-y', midX + 8, y1 + 22);

                    // Origin O at center
                    overlayCtx.beginPath();
                    overlayCtx.arc(midX, midY, 11, 0, Math.PI * 2);
                    overlayCtx.fillStyle = '#ef4444';
                    overlayCtx.fill();
                    overlayCtx.strokeStyle = '#fff';
                    overlayCtx.lineWidth = 2;
                    overlayCtx.stroke();
                    overlayCtx.font = 'bold 10px Outfit, sans-serif';
                    overlayCtx.fillStyle = '#fff';
                    overlayCtx.textAlign = 'center';
                    overlayCtx.textBaseline = 'middle';
                    overlayCtx.fillText('O', midX, midY);
                }

                overlayCtx.restore();
            }

            overlayCtx.restore(); // Restore dpr scaling
        }

        // Draw rulers with High-DPI support
        function drawRulers() {
            if (!currentImg || !chkShowRulers || !chkShowRulers.checked) {
                if (rulerXCanvas) rulerXCanvas.style.display = 'none';
                if (rulerYCanvas) rulerYCanvas.style.display = 'none';
                if (originBox) originBox.style.display = 'none';
                return;
            }

            if (!rulerXCtx || !rulerYCtx) return;

            rulerXCanvas.style.display = 'block';
            rulerYCanvas.style.display = 'block';
            originBox.style.display = 'flex';

            const wX = surface.clientWidth || 800;
            const hY = surface.clientHeight || 580;
            const dpr = window.devicePixelRatio || 1;

            const targetWX = Math.round(wX * dpr);
            const targetH24 = Math.round(24 * dpr);
            const targetHY = Math.round(hY * dpr);

            if (rulerXCanvas.width !== targetWX || rulerXCanvas.height !== targetH24) {
                rulerXCanvas.width = targetWX;
                rulerXCanvas.height = targetH24;
                rulerXCanvas.style.width = `${wX}px`;
                rulerXCanvas.style.height = `24px`;
            }

            if (rulerYCanvas.width !== targetH24 || rulerYCanvas.height !== targetHY) {
                rulerYCanvas.width = targetH24;
                rulerYCanvas.height = targetHY;
                rulerYCanvas.style.width = `24px`;
                rulerYCanvas.style.height = `${hY}px`;
            }

            // X Ruler
            rulerXCtx.save();
            rulerXCtx.setTransform(1, 0, 0, 1, 0, 0);
            rulerXCtx.clearRect(0, 0, rulerXCanvas.width, rulerXCanvas.height);
            rulerXCtx.scale(dpr, dpr);

            rulerXCtx.fillStyle = 'rgba(15, 23, 42, 0.95)';
            rulerXCtx.fillRect(0, 0, wX, 24);

            rulerXCtx.strokeStyle = 'rgba(239, 68, 68, 0.7)';
            rulerXCtx.fillStyle = '#94a3b8';
            rulerXCtx.font = '9.5px monospace';
            rulerXCtx.lineWidth = 1;

            const step = zoom >= 2 ? 20 : (zoom >= 0.8 ? 50 : 100);
            for (let ix = 0; ix <= origWidth; ix += step) {
                const sx = Math.floor(ix * zoom + panX) + 0.5;
                if (sx >= 0 && sx <= wX) {
                    const isMajor = ix % (step * 2) === 0;
                    rulerXCtx.beginPath();
                    rulerXCtx.moveTo(sx, 24);
                    rulerXCtx.lineTo(sx, isMajor ? 8 : 16);
                    rulerXCtx.stroke();

                    if (isMajor) {
                        rulerXCtx.fillText(`${ix}`, sx + 3, 11);
                    }
                }
            }
            rulerXCtx.restore();

            // Y Ruler
            rulerYCtx.save();
            rulerYCtx.setTransform(1, 0, 0, 1, 0, 0);
            rulerYCtx.clearRect(0, 0, rulerYCanvas.width, rulerYCanvas.height);
            rulerYCtx.scale(dpr, dpr);

            rulerYCtx.fillStyle = 'rgba(15, 23, 42, 0.95)';
            rulerYCtx.fillRect(0, 0, 24, hY);

            rulerYCtx.strokeStyle = 'rgba(239, 68, 68, 0.7)';
            rulerYCtx.fillStyle = '#94a3b8';
            rulerYCtx.font = '9.5px monospace';
            rulerYCtx.lineWidth = 1;

            for (let iy = 0; iy <= origHeight; iy += step) {
                const sy = Math.floor(iy * zoom + panY) + 0.5;
                if (sy >= 0 && sy <= hY) {
                    const isMajor = iy % (step * 2) === 0;
                    rulerYCtx.beginPath();
                    rulerYCtx.moveTo(24, sy);
                    rulerYCtx.lineTo(isMajor ? 8 : 16, sy);
                    rulerYCtx.stroke();

                    if (isMajor) {
                        rulerYCtx.save();
                        rulerYCtx.translate(11, sy - 3);
                        rulerYCtx.fillText(`${iy}`, 0, 0);
                        rulerYCtx.restore();
                    }
                }
            }
            rulerYCtx.restore();
        }

        // Loupe update
        function updateLoupe(ix, iy, color) {
            if (!loupeCtx || !chkShowLoupe || !chkShowLoupe.checked) {
                if (pixelLoupe) pixelLoupe.classList.add('hidden');
                return;
            }

            if (pixelLoupe) pixelLoupe.classList.remove('hidden');

            const patchSize = 13;
            const half = Math.floor(patchSize / 2);
            const srcX = Math.round(ix) - half;
            const srcY = Math.round(iy) - half;

            loupeCtx.imageSmoothingEnabled = false;
            loupeCtx.clearRect(0, 0, 130, 130);

            // Draw magnified patch from offscreen canvas
            loupeCtx.drawImage(offscreenCanvas, srcX, srcY, patchSize, patchSize, 0, 0, 130, 130);

            // Subtle pixel grid in loupe
            loupeCtx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
            loupeCtx.lineWidth = 1;
            const cellW = 130 / patchSize;
            for (let i = 0; i <= patchSize; i++) {
                loupeCtx.beginPath();
                loupeCtx.moveTo(i * cellW, 0);
                loupeCtx.lineTo(i * cellW, 130);
                loupeCtx.stroke();

                loupeCtx.beginPath();
                loupeCtx.moveTo(0, i * cellW);
                loupeCtx.lineTo(130, i * cellW);
                loupeCtx.stroke();
            }

            const coords = calculateCoordinates(ix, iy);
            if (loupeInfoText) {
                loupeInfoText.textContent = `X: ${coords.formattedX} | Y: ${coords.formattedY} | ${color.hex}`;
            }
        }

        // Add a pinned point
        function addPinnedPoint(ix, iy) {
            if (!currentImg) return;
            const coords = calculateCoordinates(ix, iy);
            const color = getPixelColor(ix, iy);

            const pt = {
                id: nextPointId++,
                ix: Math.round(ix),
                iy: Math.round(iy),
                rawX: coords.rawX,
                rawY: coords.rawY,
                formattedX: coords.formattedX,
                formattedY: coords.formattedY,
                hex: color.hex,
                rgb: color.rgb
            };

            points.push(pt);
            updatePointsTable();
            redrawAll();

            window.showToast(`📍 Đã ghim điểm #${pt.id}: (${pt.formattedX}, ${pt.formattedY})`);
        }

        // Delete point
        function deletePoint(id) {
            const pt = points.find(p => p.id === id);
            points = points.filter(p => p.id !== id);
            updatePointsTable();
            redrawAll();
            if (pt) window.showToast(`🗑️ Đã xóa điểm #${pt.id}`);
        }

        // Undo / Delete last pinned point
        function undoLastPoint() {
            if (points.length === 0) {
                window.showToast('ℹ️ Chưa có điểm nào để xóa.');
                return;
            }
            const removed = points.pop();
            updatePointsTable();
            redrawAll();
            window.showToast(`↩️ Đã xóa điểm vừa chấm: #${removed.id} (${removed.formattedX}, ${removed.formattedY})`);
        }

        // Update Points Table & Measurement Stats
        function updatePointsTable() {
            if (!pointsTableBody) return;
            if (pointCountEl) pointCountEl.textContent = points.length;

            if (points.length === 0) {
                pointsTableBody.innerHTML = `
                    <tr id="coordEmptyPointsRow">
                        <td colspan="5" style="text-align: center; color: #64748b; padding: 20px 8px;">
                            <i class="fa-solid fa-location-dot" style="font-size: 20px; display: block; margin-bottom: 6px; opacity: 0.5;"></i>
                            Chưa có điểm nào được ghim.<br>Hãy click vào ảnh bên phải để đánh dấu.
                        </td>
                    </tr>
                `;
                if (statsCard) statsCard.classList.add('hidden');
                return;
            }

            pointsTableBody.innerHTML = '';
            points.forEach(pt => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><span class="coord-pin-badge">${pt.id}</span></td>
                    <td><span class="coord-num-chip">${pt.formattedX}</span></td>
                    <td><span class="coord-num-chip">${pt.formattedY}</span></td>
                    <td>
                        <span class="coord-color-chip">
                            <span class="swatch" style="background-color: ${pt.hex};"></span>
                            <span>${pt.hex}</span>
                        </span>
                    </td>
                    <td style="text-align: right;">
                        <button type="button" class="btn-del-point" data-id="${pt.id}" title="Xóa điểm này">
                            <i class="fa-solid fa-trash-can"></i>
                        </button>
                    </td>
                `;
                tr.querySelector('.btn-del-point').onclick = () => deletePoint(pt.id);
                pointsTableBody.appendChild(tr);
            });

            // Measurement Stats
            if (points.length >= 2) {
                if (statsCard) statsCard.classList.remove('hidden');
                const last = points[points.length - 1];
                const prev = points[points.length - 2];
                const dist = Math.round(Math.hypot(last.ix - prev.ix, last.iy - prev.iy));
                if (statDistance) statDistance.textContent = `${dist} px (từ #${prev.id} đến #${last.id})`;

                let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
                points.forEach(p => {
                    minX = Math.min(minX, p.ix);
                    maxX = Math.max(maxX, p.ix);
                    minY = Math.min(minY, p.iy);
                    maxY = Math.max(maxY, p.iy);
                });
                const boxW = Math.round(maxX - minX);
                const boxH = Math.round(maxY - minY);
                const area = (boxW * boxH).toLocaleString();
                if (statBBox) statBBox.textContent = `${boxW} x ${boxH} px (S = ${area} px²)`;
            } else {
                if (statsCard) statsCard.classList.add('hidden');
            }
        }

        // ==========================================
        // MOUSE & KEYBOARD EVENT HANDLERS
        // ==========================================
        surface.addEventListener('mousemove', (e) => {
            if (!currentImg) return;
            const rect = surface.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;

            if (isPanning) {
                panX += (e.clientX - panStartX);
                panY += (e.clientY - panStartY);
                panStartX = e.clientX;
                panStartY = e.clientY;
                redrawAll();
                return;
            }

            // Calculate image pixel coords
            const ix = (sx - panX) / zoom;
            const iy = (sy - panY) / zoom;
            const inside = (ix >= 0 && ix <= origWidth && iy >= 0 && iy <= origHeight);

            mouseImagePos = { ix, iy, screenX: sx, screenY: sy, inside };

            if (inside) {
                // Check if hovering near an existing pinned point (14px radius)
                const hitRadius = 14 / zoom;
                const isHoveringPoint = points.some(p => Math.hypot(p.ix - ix, p.iy - iy) <= hitRadius);
                if (isHoveringPoint) {
                    surface.style.cursor = 'pointer';
                } else if (isSpacePressed) {
                    surface.style.cursor = 'grab';
                } else {
                    surface.style.cursor = 'crosshair';
                }

                const coords = calculateCoordinates(ix, iy);
                const color = getPixelColor(ix, iy);

                // HUD updates
                if (hudX) hudX.textContent = `X: ${coords.formattedX}`;
                if (hudY) hudY.textContent = `Y: ${coords.formattedY}`;
                if (hudColorSwatch) hudColorSwatch.style.backgroundColor = color.hex;
                if (hudColorHex) hudColorHex.textContent = color.hex;
                if (hudColorRgb) hudColorRgb.textContent = color.rgb;

                // Tooltip follow
                if (floatingTooltip && tooltipCoordsText) {
                    floatingTooltip.classList.remove('hidden');
                    floatingTooltip.style.left = `${sx}px`;
                    floatingTooltip.style.top = `${sy}px`;
                    if (isHoveringPoint) {
                        tooltipCoordsText.innerHTML = `<span style="color: #f87171;">Click hoặc Chuột phải để xóa điểm</span>`;
                    } else {
                        tooltipCoordsText.textContent = `X: ${coords.formattedX}, Y: ${coords.formattedY}`;
                    }
                }

                // Loupe update
                updateLoupe(ix, iy, color);
            } else {
                surface.style.cursor = 'default';
                if (floatingTooltip) floatingTooltip.classList.add('hidden');
                if (pixelLoupe) pixelLoupe.classList.add('hidden');
            }

            drawOverlay();
        });

        surface.addEventListener('mouseleave', () => {
            mouseImagePos = null;
            surface.style.cursor = 'default';
            if (floatingTooltip) floatingTooltip.classList.add('hidden');
            if (pixelLoupe) pixelLoupe.classList.add('hidden');
            if (currentImg) drawOverlay();
        });

        // Click to pin point (or click directly on an existing point to delete it!)
        surface.addEventListener('click', (e) => {
            if (!currentImg || isPanning) return;
            const rect = surface.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;

            const ix = (sx - panX) / zoom;
            const iy = (sy - panY) / zoom;

            if (ix >= 0 && ix <= origWidth && iy >= 0 && iy <= origHeight) {
                // If user clicks directly on an existing pin (radius 14px on screen), delete that pin!
                const hitRadius = 14 / zoom;
                const hitIndex = points.findIndex(p => Math.hypot(p.ix - ix, p.iy - iy) <= hitRadius);
                if (hitIndex !== -1) {
                    const removed = points.splice(hitIndex, 1)[0];
                    updatePointsTable();
                    redrawAll();
                    window.showToast(`🗑️ Đã xóa điểm #${removed.id} (${removed.formattedX}, ${removed.formattedY})`);
                    return;
                }
                addPinnedPoint(ix, iy);
            }
        });

        // Right-Click (contextmenu): Delete clicked point or undo last point
        surface.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            if (!currentImg) return;
            const rect = surface.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;

            const ix = (sx - panX) / zoom;
            const iy = (sy - panY) / zoom;

            const hitRadius = 16 / zoom;
            const hitIndex = points.findIndex(p => Math.hypot(p.ix - ix, p.iy - iy) <= hitRadius);
            if (hitIndex !== -1) {
                const removed = points.splice(hitIndex, 1)[0];
                updatePointsTable();
                redrawAll();
                window.showToast(`🗑️ Đã xóa điểm #${removed.id} (${removed.formattedX}, ${removed.formattedY})`);
            } else {
                undoLastPoint();
            }
        });

        // Mouse Pan (Space / Middle Click / Drag)
        surface.addEventListener('mousedown', (e) => {
            if (e.button === 1 || isSpacePressed) {
                isPanning = true;
                panStartX = e.clientX;
                panStartY = e.clientY;
                surface.classList.add('is-panning');
                e.preventDefault();
            }
        });

        window.addEventListener('mouseup', () => {
            if (isPanning) {
                isPanning = false;
                surface.classList.remove('is-panning');
            }
        });

        window.addEventListener('keydown', (e) => {
            if (e.code === 'Space' && !e.target.matches('input, textarea, select')) {
                isSpacePressed = true;
                surface.classList.add('is-panning');
                e.preventDefault();
            }

            // Keyboard shortcut for Undo Point (Ctrl+Z or Delete / Backspace)
            if (viewCoordinates && !viewCoordinates.classList.contains('hidden') && !e.target.matches('input, textarea, select')) {
                if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {
                    e.preventDefault();
                    undoLastPoint();
                } else if (e.key === 'Delete' || e.key === 'Backspace') {
                    if (points.length > 0) {
                        e.preventDefault();
                        undoLastPoint();
                    }
                }
            }
        });

        window.addEventListener('keyup', (e) => {
            if (e.code === 'Space') {
                isSpacePressed = false;
                if (!isPanning) surface.classList.remove('is-panning');
            }
        });

        // Wheel Zoom (centered on cursor)
        surface.addEventListener('wheel', (e) => {
            if (!currentImg) return;
            e.preventDefault();
            const rect = surface.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const prevZoom = zoom;
            const factor = e.deltaY < 0 ? 1.15 : 0.85;
            zoom = Math.max(0.1, Math.min(20.0, zoom * factor));

            // Adjust pan so mouse point remains stationary
            panX = mx - (mx - panX) * (zoom / prevZoom);
            panY = my - (my - panY) * (zoom / prevZoom);

            redrawAll();
        }, { passive: false });

        // Zoom button controls
        if (btnZoomIn) {
            btnZoomIn.onclick = () => {
                if (!currentImg) return;
                const prevZoom = zoom;
                zoom = Math.min(20.0, zoom * 1.25);
                const sW = surface.clientWidth / 2;
                const sH = surface.clientHeight / 2;
                panX = sW - (sW - panX) * (zoom / prevZoom);
                panY = sH - (sH - panY) * (zoom / prevZoom);
                redrawAll();
            };
        }
        if (btnZoomOut) {
            btnZoomOut.onclick = () => {
                if (!currentImg) return;
                const prevZoom = zoom;
                zoom = Math.max(0.1, zoom * 0.8);
                const sW = surface.clientWidth / 2;
                const sH = surface.clientHeight / 2;
                panX = sW - (sW - panX) * (zoom / prevZoom);
                panY = sH - (sH - panY) * (zoom / prevZoom);
                redrawAll();
            };
        }
        if (btnZoom100) {
            btnZoom100.onclick = () => {
                if (!currentImg) return;
                zoom = 1.0;
                panX = Math.round((surface.clientWidth - origWidth) / 2);
                panY = Math.round((surface.clientHeight - origHeight) / 2);
                redrawAll();
            };
        }
        if (btnZoomFit) {
            btnZoomFit.onclick = fitToWorkspace;
        }
        if (btnResetView) {
            btnResetView.onclick = fitToWorkspace;
        }

        // Toggles change redraw
        [originSelect, unitSelect, chkShowAxes, chkShowRulers, chkShowCrosshair, chkShowGrid, chkShowLoupe, chkConnectPoints].forEach(el => {
            if (el) el.addEventListener('change', () => {
                // Update formatted coordinates for all points if unit/origin changed
                points.forEach(p => {
                    const c = calculateCoordinates(p.ix, p.iy);
                    p.formattedX = c.formattedX;
                    p.formattedY = c.formattedY;
                });
                updatePointsTable();
                redrawAll();
            });
        });

        // Undo last pinned point
        if (btnUndoPoints) {
            btnUndoPoints.onclick = undoLastPoint;
        }
        if (btnUndoTop) {
            btnUndoTop.onclick = undoLastPoint;
        }

        // Clear points
        if (btnClearPoints) {
            btnClearPoints.onclick = () => {
                if (points.length === 0) return;
                points = [];
                nextPointId = 1;
                updatePointsTable();
                redrawAll();
                window.showToast('🗑️ Đã xóa toàn bộ điểm đã ghim!');
            };
        }

        // Remove image
        if (btnRemoveImg) {
            btnRemoveImg.onclick = () => {
                currentImg = null;
                origWidth = 0;
                origHeight = 0;
                points = [];
                nextPointId = 1;
                if (previewWrapper) previewWrapper.classList.add('hidden');
                if (dropPrompt) dropPrompt.classList.remove('hidden');
                if (workspace) workspace.classList.add('hidden');
                if (emptyState) emptyState.classList.remove('hidden');
                if (fileBadge) fileBadge.classList.add('hidden');
                updatePointsTable();
                window.showToast('Đã đóng ảnh hiện tại.');
            };
        }

        // ==========================================
        // EXPORT ACTIONS
        // ==========================================
        if (btnCopyText) {
            btnCopyText.onclick = () => {
                if (points.length === 0) {
                    window.showToast('⚠️ Chưa có điểm nào được ghim để sao chép!');
                    return;
                }
                const text = points.map(p => `#${p.id}: (${p.formattedX}, ${p.formattedY})`).join(' | ');
                navigator.clipboard.writeText(text).then(() => {
                    window.showToast('📋 Đã sao chép tọa độ vào bộ nhớ tạm!');
                });
            };
        }

        if (btnCopyJson) {
            btnCopyJson.onclick = () => {
                if (points.length === 0) {
                    window.showToast('⚠️ Chưa có điểm nào được ghim!');
                    return;
                }
                const data = points.map(p => ({
                    id: p.id,
                    x: p.formattedX,
                    y: p.formattedY,
                    pixelX: p.ix,
                    pixelY: p.iy,
                    colorHex: p.hex
                }));
                navigator.clipboard.writeText(JSON.stringify(data, null, 2)).then(() => {
                    window.showToast('📋 Đã sao chép dữ liệu JSON vào bộ nhớ tạm!');
                });
            };
        }

        if (btnExportCsv) {
            btnExportCsv.onclick = () => {
                if (points.length === 0) {
                    window.showToast('⚠️ Chưa có điểm nào để xuất CSV!');
                    return;
                }
                let csv = 'ID,X,Y,Pixel_X,Pixel_Y,Color_HEX\n';
                points.forEach(p => {
                    csv += `${p.id},"${p.formattedX}","${p.formattedY}",${p.ix},${p.iy},"${p.hex}"\n`;
                });
                const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `ClarityAI_Coordinates_${Date.now()}.csv`;
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
                window.showToast('📊 Đã xuất file CSV thành công!');
            };
        }

        // Download full-resolution image annotated with axes & pinned points
        if (btnDownloadAnnotated) {
            btnDownloadAnnotated.onclick = () => {
                if (!currentImg) {
                    window.showToast('⚠️ Chưa có hình ảnh để xuất!');
                    return;
                }

                const exportCanvas = document.createElement('canvas');
                exportCanvas.width = origWidth;
                exportCanvas.height = origHeight;
                const eCtx = exportCanvas.getContext('2d');

                // 1. Draw base original image
                eCtx.drawImage(currentImg, 0, 0);

                // 2. Connected lines
                if (chkConnectPoints && chkConnectPoints.checked && points.length >= 2) {
                    eCtx.save();
                    eCtx.strokeStyle = '#06b6d4';
                    eCtx.lineWidth = Math.max(2, Math.round(origWidth / 400));
                    eCtx.setLineDash([8, 6]);
                    eCtx.beginPath();
                    points.forEach((p, i) => {
                        if (i === 0) eCtx.moveTo(p.ix, p.iy);
                        else eCtx.lineTo(p.ix, p.iy);
                    });
                    eCtx.stroke();
                    eCtx.restore();
                }

                // 3. Axes
                if (chkShowAxes && chkShowAxes.checked) {
                    eCtx.save();
                    const origin = originSelect ? originSelect.value : 'top-left';
                    const lw = Math.max(3, Math.round(origWidth / 250));
                    eCtx.strokeStyle = '#ef4444';
                    eCtx.fillStyle = '#ef4444';
                    eCtx.lineWidth = lw;

                    if (origin === 'top-left') {
                        // Top line
                        eCtx.beginPath();
                        eCtx.moveTo(0, 0);
                        eCtx.lineTo(origWidth, 0);
                        eCtx.stroke();

                        // Left line
                        eCtx.beginPath();
                        eCtx.moveTo(0, 0);
                        eCtx.lineTo(0, origHeight);
                        eCtx.stroke();

                        // Origin badge O
                        const rad = Math.max(14, Math.round(origWidth / 40));
                        eCtx.beginPath();
                        eCtx.arc(rad, rad, rad, 0, Math.PI * 2);
                        eCtx.fillStyle = '#ef4444';
                        eCtx.fill();
                        eCtx.strokeStyle = '#ffffff';
                        eCtx.lineWidth = Math.max(2, rad / 5);
                        eCtx.stroke();

                        eCtx.fillStyle = '#ffffff';
                        eCtx.font = `bold ${Math.round(rad * 1.1)}px Outfit, sans-serif`;
                        eCtx.textAlign = 'center';
                        eCtx.textBaseline = 'middle';
                        eCtx.fillText('O', rad, rad);

                        // Axis labels
                        eCtx.fillStyle = '#ef4444';
                        eCtx.font = `italic bold ${Math.round(rad * 1.4)}px Outfit, sans-serif`;
                        eCtx.fillText('x', origWidth - rad, rad * 1.5);
                        eCtx.fillText('y', rad * 1.5, origHeight - rad);
                    }
                    eCtx.restore();
                }

                // 4. Pins
                const pinRadius = Math.max(10, Math.round(origWidth / 70));
                points.forEach(pt => {
                    eCtx.save();
                    eCtx.beginPath();
                    eCtx.arc(pt.ix, pt.iy, pinRadius, 0, Math.PI * 2);
                    eCtx.fillStyle = '#ef4444';
                    eCtx.fill();
                    eCtx.strokeStyle = '#ffffff';
                    eCtx.lineWidth = Math.max(2, pinRadius / 4);
                    eCtx.stroke();

                    // Text ID
                    eCtx.fillStyle = '#ffffff';
                    eCtx.font = `bold ${Math.round(pinRadius * 0.9)}px Outfit, sans-serif`;
                    eCtx.textAlign = 'center';
                    eCtx.textBaseline = 'middle';
                    eCtx.fillText(`${pt.id}`, pt.ix, pt.iy);

                    // Label badge
                    const label = `(${pt.formattedX}, ${pt.formattedY})`;
                    eCtx.font = `bold ${Math.round(pinRadius * 0.8)}px monospace`;
                    const tW = eCtx.measureText(label).width;
                    const bX = pt.ix + pinRadius + 4;
                    const bY = pt.iy - pinRadius / 2;
                    const bH = pinRadius * 1.5;

                    eCtx.fillStyle = 'rgba(15, 23, 42, 0.9)';
                    eCtx.beginPath();
                    eCtx.roundRect(bX, bY, tW + 8, bH, 4);
                    eCtx.fill();
                    eCtx.strokeStyle = '#ef4444';
                    eCtx.lineWidth = 1.5;
                    eCtx.stroke();

                    eCtx.fillStyle = '#f87171';
                    eCtx.textAlign = 'left';
                    eCtx.textBaseline = 'middle';
                    eCtx.fillText(label, bX + 4, bY + bH / 2);

                    eCtx.restore();
                });

                exportCanvas.toBlob(blob => {
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    const base = currentFileName.replace(/\.[^/.]+$/, '');
                    a.href = url;
                    a.download = `ClarityAI_Annotated_${base}.png`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);
                    URL.revokeObjectURL(url);
                    window.showToast('📸 Đã xuất ảnh kèm hệ trục và tọa độ thành công!');
                }, 'image/png');
            };
        }

        // ==========================================
        // FILE UPLOAD & PRESET HANDLERS
        // ==========================================
        if (dropZone && fileInput) {
            dropZone.addEventListener('click', (e) => {
                if (e.target.closest('.btn-remove-file')) return;
                fileInput.click();
            });

            fileInput.addEventListener('change', () => {
                if (fileInput.files && fileInput.files[0]) {
                    const f = fileInput.files[0];
                    const reader = new FileReader();
                    reader.onload = (e) => loadCoordImage(e.target.result, f.name);
                    reader.readAsDataURL(f);
                }
            });

            ['dragenter', 'dragover'].forEach(evt => {
                dropZone.addEventListener(evt, (e) => {
                    e.preventDefault();
                    dropZone.classList.add('drag-over');
                });
            });

            ['dragleave', 'drop'].forEach(evt => {
                dropZone.addEventListener(evt, (e) => {
                    e.preventDefault();
                    dropZone.classList.remove('drag-over');
                });
            });

            dropZone.addEventListener('drop', (e) => {
                if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
                    const f = e.dataTransfer.files[0];
                    const reader = new FileReader();
                    reader.onload = (ev) => loadCoordImage(ev.target.result, f.name);
                    reader.readAsDataURL(f);
                }
            });
        }

        // Clipboard Paste (Ctrl+V)
        window.addEventListener('paste', (e) => {
            const activeCoordTab = document.getElementById('tabBtnCoordinates');
            if (!activeCoordTab || !activeCoordTab.classList.contains('active')) return;

            const items = (e.clipboardData || e.originalEvent.clipboardData).items;
            for (let i = 0; i < items.length; i++) {
                if (items[i].type.indexOf('image') !== -1) {
                    const blob = items[i].getAsFile();
                    const reader = new FileReader();
                    reader.onload = (ev) => loadCoordImage(ev.target.result, 'clipboard_image.png');
                    reader.readAsDataURL(blob);
                    window.showToast('📋 Đã dán ảnh từ bộ nhớ tạm clipboard!');
                    break;
                }
            }
        });

        // Sample Presets
        const sampleFrameUrl = '/static/samples/sample_coordinates_frame.png';
        const samplePortraitUrl = '/static/samples/sample_portrait_lowres.jpg';
        const sampleAnimeUrl = '/static/samples/sample_anime_lowres.jpg';

        if (btnSampleFrame) {
            btnSampleFrame.onclick = () => loadCoordImage(sampleFrameUrl, 'sample_frame_oxy.png');
        }
        if (btnEmptySampleFrame) {
            btnEmptySampleFrame.onclick = () => loadCoordImage(sampleFrameUrl, 'sample_frame_oxy.png');
        }
        if (btnSamplePortrait) {
            btnSamplePortrait.onclick = () => loadCoordImage(samplePortraitUrl, 'sample_portrait.jpg');
        }
        if (btnSampleAnime) {
            btnSampleAnime.onclick = () => loadCoordImage(sampleAnimeUrl, 'sample_anime.jpg');
        }

        // Reuse Last Processed Image
        if (btnReuseLast) {
            btnReuseLast.onclick = () => {
                const url = window.currentActiveResultUrl;
                if (url) {
                    const name = url.split('/').pop() || 'last_result.png';
                    loadCoordImage(url, name);
                } else {
                    window.showToast('ℹ️ Chưa có ảnh nào vừa được xử lý gần đây.');
                }
            };
        }

        // Window resize re-renders overlay & rulers
        window.addEventListener('resize', () => {
            if (currentImg) {
                redrawAll();
            }
        });
    }

    // Initialize Coordinate Inspector
    
    // ==========================================================================
    // 14. AI SVG & VECTOR STUDIO (BIDIRECTIONAL XML <-> SVG & LOCAL AI VECTOR)
    // ==========================================================================
    function initSvgStudio() {
        // Mode Sub-Navigation
        const btnSvgSubModeXml = document.getElementById('btnSvgSubModeXml');
        const btnSvgSubModeVector = document.getElementById('btnSvgSubModeVector');
        const svgSubPanelXml = document.getElementById('svgSubPanelXml');
        const svgSubPanelVector = document.getElementById('svgSubPanelVector');

        function switchSvgSubMode(mode) {
            if (btnSvgSubModeXml) btnSvgSubModeXml.classList.toggle('active', mode === 'xml');
            if (btnSvgSubModeVector) btnSvgSubModeVector.classList.toggle('active', mode === 'vector');
            if (svgSubPanelXml) svgSubPanelXml.classList.toggle('hidden', mode !== 'xml');
            if (svgSubPanelVector) svgSubPanelVector.classList.toggle('hidden', mode !== 'vector');
        }

        if (btnSvgSubModeXml) btnSvgSubModeXml.addEventListener('click', () => switchSvgSubMode('xml'));
        if (btnSvgSubModeVector) btnSvgSubModeVector.addEventListener('click', () => switchSvgSubMode('vector'));

        // ----------------------------------------------------------------------
        // SUB-MODE 1: SVG ⇋ XML & AI ASSISTANT
        // ----------------------------------------------------------------------
        const svgDropZone = document.getElementById('svgDropZone');
        const svgFileInput = document.getElementById('svgFileInput');
        const svgXmlEditor = document.getElementById('svgXmlEditor');
        const svgXmlStatusBadge = document.getElementById('svgXmlStatusBadge');
        const svgXmlErrorAlert = document.getElementById('svgXmlErrorAlert');
        const svgXmlErrorMsg = document.getElementById('svgXmlErrorMsg');
        const svgCharCount = document.getElementById('svgCharCount');
        const svgLineCount = document.getElementById('svgLineCount');

        const svgStageViewport = document.getElementById('svgStageViewport');
        const svgStageEmptyPrompt = document.getElementById('svgStageEmptyPrompt');
        const svgStageContent = document.getElementById('svgStageContent');
        const svgZoomLevelText = document.getElementById('svgZoomLevelText');

        const btnSvgZoomIn = document.getElementById('btnSvgZoomIn');
        const btnSvgZoomOut = document.getElementById('btnSvgZoomOut');
        const btnSvgZoomReset = document.getElementById('btnSvgZoomReset');
        const btnSvgBgChecker = document.getElementById('btnSvgBgChecker');
        const btnSvgBgDark = document.getElementById('btnSvgBgDark');
        const btnSvgBgLight = document.getElementById('btnSvgBgLight');

        const svgInspectComplexity = document.getElementById('svgInspectComplexity');
        const svgInspectDims = document.getElementById('svgInspectDims');
        const svgInspectViewBox = document.getElementById('svgInspectViewBox');
        const svgInspectPaths = document.getElementById('svgInspectPaths');
        const svgInspectElements = document.getElementById('svgInspectElements');
        const svgInspectPalette = document.getElementById('svgInspectPalette');

        const btnBeautifySvgXml = document.getElementById('btnBeautifySvgXml');
        const btnMinifySvgXml = document.getElementById('btnMinifySvgXml');
        const btnCopySvgXml = document.getElementById('btnCopySvgXml');
        const btnRenderXmlToSvg = document.getElementById('btnRenderXmlToSvg');
        const btnDownloadSvgCurrent = document.getElementById('btnDownloadSvgCurrent');
        const btnSaveSvgXmlDownloads = document.getElementById('btnSaveSvgXmlDownloads');
        const btnExportSvgPng = document.getElementById('btnExportSvgPng');

        const svgAiPromptInput = document.getElementById('svgAiPromptInput');
        const btnSvgAiGenerate = document.getElementById('btnSvgAiGenerate');
        const btnSvgAiExplain = document.getElementById('btnSvgAiExplain');
        const btnSvgAiOptimize = document.getElementById('btnSvgAiOptimize');
        const btnSvgAiFix = document.getElementById('btnSvgAiFix');
        const selSvgPalette = document.getElementById('selSvgPalette');
        const btnSvgAiRecolor = document.getElementById('btnSvgAiRecolor');

        const svgAiExplainContainer = document.getElementById('svgAiExplainContainer');
        const svgAiExplainText = document.getElementById('svgAiExplainText');
        const btnCloseSvgAiExplain = document.getElementById('btnCloseSvgAiExplain');

        const btnSampleSvgShield = document.getElementById('btnSampleSvgShield');
        const btnSampleSvgLogo = document.getElementById('btnSampleSvgLogo');
        const btnSampleSvgSparkle = document.getElementById('btnSampleSvgSparkle');

        let currentSvgZoom = 1.0;
        let lastRenderedXml = '';

        function applySvgZoom() {
            if (svgStageContent) {
                svgStageContent.style.transform = `scale(${currentSvgZoom})`;
            }
            if (svgZoomLevelText) {
                svgZoomLevelText.textContent = `${Math.round(currentSvgZoom * 100)}%`;
            }
        }

        if (btnSvgZoomIn) {
            btnSvgZoomIn.addEventListener('click', () => {
                currentSvgZoom = Math.min(4.0, currentSvgZoom + 0.25);
                applySvgZoom();
            });
        }
        if (btnSvgZoomOut) {
            btnSvgZoomOut.addEventListener('click', () => {
                currentSvgZoom = Math.max(0.25, currentSvgZoom - 0.25);
                applySvgZoom();
            });
        }
        if (btnSvgZoomReset) {
            btnSvgZoomReset.addEventListener('click', () => {
                currentSvgZoom = 1.0;
                applySvgZoom();
            });
        }

        // Background Controls
        const bgButtons = [
            { btn: btnSvgBgChecker, cls: 'bg-checkerboard' },
            { btn: btnSvgBgDark, cls: 'bg-dark' },
            { btn: btnSvgBgLight, cls: 'bg-light' }
        ];

        bgButtons.forEach(item => {
            if (!item.btn) return;
            item.btn.addEventListener('click', () => {
                bgButtons.forEach(b => b.btn && b.btn.classList.remove('active'));
                item.btn.classList.add('active');
                if (svgStageViewport) {
                    svgStageViewport.classList.remove('bg-checkerboard', 'bg-dark', 'bg-light');
                    svgStageViewport.classList.add(item.cls);
                }
            });
        });

        // Parse and Render SVG Live
        function renderLiveSvg(xmlText, shouldUpdateEditor = false) {
            const clean = (xmlText || '').trim();
            if (!clean) {
                if (svgStageEmptyPrompt) svgStageEmptyPrompt.classList.remove('hidden');
                if (svgStageContent) svgStageContent.classList.add('hidden');
                if (svgXmlStatusBadge) {
                    svgXmlStatusBadge.className = 'preview-badge badge-idle';
                    svgXmlStatusBadge.textContent = 'Chờ mã XML';
                }
                if (svgXmlErrorAlert) svgXmlErrorAlert.classList.add('hidden');
                return;
            }

            if (shouldUpdateEditor && svgXmlEditor) {
                svgXmlEditor.value = clean;
            }

            // Update stats
            if (svgCharCount) svgCharCount.textContent = `${clean.length.toLocaleString()} ký tự`;
            if (svgLineCount) svgLineCount.textContent = `${clean.split('\n').length} dòng`;

            // Validate with DOMParser
            try {
                const parser = new DOMParser();
                const doc = parser.parseFromString(clean, 'image/svg+xml');
                const parserError = doc.querySelector('parsererror');

                if (parserError) {
                    if (svgXmlStatusBadge) {
                        svgXmlStatusBadge.className = 'preview-badge badge-error';
                        svgXmlStatusBadge.textContent = 'Lỗi cú pháp XML';
                    }
                    if (svgXmlErrorAlert) {
                        svgXmlErrorAlert.classList.remove('hidden');
                        const errTxt = parserError.textContent.replace(/Below is a rendering of the page up to the first error\./gi, '');
                        if (svgXmlErrorMsg) svgXmlErrorMsg.textContent = errTxt.slice(0, 150);
                    }
                    return false;
                }

                // XML is valid
                if (svgXmlStatusBadge) {
                    svgXmlStatusBadge.className = 'preview-badge badge-success';
                    svgXmlStatusBadge.textContent = 'Mã XML hợp lệ 100%';
                }
                if (svgXmlErrorAlert) svgXmlErrorAlert.classList.add('hidden');

                if (svgStageEmptyPrompt) svgStageEmptyPrompt.classList.add('hidden');
                if (svgStageContent) {
                    svgStageContent.classList.remove('hidden');
                    svgStageContent.innerHTML = clean;
                }

                lastRenderedXml = clean;
                inspectSvgDom(doc);
                return true;
            } catch (ex) {
                if (svgXmlStatusBadge) {
                    svgXmlStatusBadge.className = 'preview-badge badge-error';
                    svgXmlStatusBadge.textContent = 'Lỗi cú pháp';
                }
                return false;
            }
        }

        function inspectSvgDom(doc) {
            const svgEl = doc.querySelector('svg');
            if (!svgEl) return;

            const w = svgEl.getAttribute('width') || 'Tự do';
            const h = svgEl.getAttribute('height') || 'Tự do';
            const vb = svgEl.getAttribute('viewBox') || 'Không có';

            const paths = doc.querySelectorAll('path').length;
            const allElements = doc.querySelectorAll('*').length - 1; // subtract svg tag

            if (svgInspectDims) svgInspectDims.textContent = `${w} × ${h}`;
            if (svgInspectViewBox) svgInspectViewBox.textContent = vb;
            if (svgInspectPaths) svgInspectPaths.textContent = `${paths.toLocaleString()} paths`;
            if (svgInspectElements) svgInspectElements.textContent = `${allElements.toLocaleString()} thẻ`;

            if (svgInspectComplexity) {
                if (paths > 1500) {
                    svgInspectComplexity.textContent = 'Chi tiết Rất Cao';
                } else if (paths > 200) {
                    svgInspectComplexity.textContent = 'Đồ Họa Minh Họa';
                } else if (paths > 20) {
                    svgInspectComplexity.textContent = 'Logo / Flat Art';
                } else {
                    svgInspectComplexity.textContent = 'Icon Tối Giản';
                }
            }

            // Color palette extraction
            const colorMap = {};
            const elements = doc.querySelectorAll('*');
            elements.forEach(el => {
                const fill = el.getAttribute('fill');
                const stroke = el.getAttribute('stroke');
                [fill, stroke].forEach(c => {
                    if (c && !['none', 'transparent', 'inherit', 'currentcolor'].includes(c.toLowerCase())) {
                        const cleanC = c.trim().toUpperCase();
                        colorMap[cleanC] = (colorMap[cleanC] || 0) + 1;
                    }
                });
            });

            if (svgInspectPalette) {
                svgInspectPalette.innerHTML = '';
                const sortedColors = Object.entries(colorMap).sort((a, b) => b[1] - a[1]);
                if (sortedColors.length === 0) {
                    svgInspectPalette.innerHTML = '<span class="text-muted" style="font-size: 12px;">Đồ họa không sử dụng màu cố định</span>';
                } else {
                    sortedColors.slice(0, 16).forEach(([hex, count]) => {
                        const pill = document.createElement('button');
                        pill.type = 'button';
                        pill.className = 'swatch-pill';
                        pill.title = `Bấm để sao chép mã màu ${hex} (${count} lần dùng)`;
                        pill.innerHTML = `<span class="swatch-color-dot" style="background-color: ${hex}"></span><span>${hex}</span>`;
                        pill.onclick = () => {
                            navigator.clipboard.writeText(hex);
                            showToast(`Đã sao chép mã màu ${hex} vào clipboard!`, 'success');
                        };
                        svgInspectPalette.appendChild(pill);
                    });
                }
            }
        }

        // Editor Input with Debounce
        let editorTimer;
        if (svgXmlEditor) {
            svgXmlEditor.addEventListener('input', () => {
                clearTimeout(editorTimer);
                editorTimer = setTimeout(() => {
                    renderLiveSvg(svgXmlEditor.value);
                }, 200);
            });
        }

        // Format / Minify / Copy Buttons
        if (btnCopySvgXml) {
            btnCopySvgXml.addEventListener('click', () => {
                const code = svgXmlEditor ? svgXmlEditor.value : '';
                if (!code) {
                    showToast('Chưa có mã SVG để sao chép', 'warning');
                    return;
                }
                navigator.clipboard.writeText(code);
                showToast('Đã sao chép toàn bộ mã SVG XML!', 'success');
            });
        }

        if (btnBeautifySvgXml) {
            btnBeautifySvgXml.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value : '';
                if (!code) return;
                try {
                    const fd = new FormData();
                    fd.append('action', 'optimize');
                    fd.append('svg_xml', code);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success' && res.data.formatted_xml) {
                        renderLiveSvg(res.data.formatted_xml, true);
                        showToast('Đã định dạng mã XML đẹp mắt!', 'success');
                    }
                } catch (e) {
                    showToast('Lỗi format: ' + e.message, 'error');
                }
            });
        }

        if (btnMinifySvgXml) {
            btnMinifySvgXml.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value : '';
                if (!code) return;
                try {
                    const fd = new FormData();
                    fd.append('action', 'optimize');
                    fd.append('svg_xml', code);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success' && res.data.minified_xml) {
                        renderLiveSvg(res.data.minified_xml, true);
                        showToast(`Đã nén mã XML! Tiết kiệm ${res.data.saved_bytes} bytes (${res.data.saved_pct}%).`, 'success');
                    }
                } catch (e) {
                    showToast('Lỗi nén mã: ' + e.message, 'error');
                }
            });
        }

        // Upload SVG file
        if (svgFileInput) {
            svgFileInput.addEventListener('change', async (e) => {
                const file = e.target.files && e.target.files[0];
                if (!file) return;
                const fd = new FormData();
                fd.append('svg_file', file);
                try {
                    showToast('Đang đọc cấu trúc SVG...', 'info');
                    const resp = await fetch('/api/svg/svg-to-xml', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success') {
                        renderLiveSvg(res.xml_content || res.raw_xml, true);
                        showToast(`Đã nạp file SVG: ${file.name} thành công!`, 'success');
                    } else {
                        showToast(res.message || 'Lỗi đọc SVG', 'error');
                    }
                } catch (err) {
                    showToast('Lỗi tải SVG: ' + err.message, 'error');
                }
                svgFileInput.value = '';
            });
        }

        if (svgDropZone) {
            svgDropZone.addEventListener('click', () => svgFileInput && svgFileInput.click());
            svgDropZone.addEventListener('dragover', (e) => { e.preventDefault(); svgDropZone.classList.add('drag-over'); });
            svgDropZone.addEventListener('dragleave', () => svgDropZone.classList.remove('drag-over'));
            svgDropZone.addEventListener('drop', (e) => {
                e.preventDefault();
                svgDropZone.classList.remove('drag-over');
                if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                    if (svgFileInput) {
                        svgFileInput.files = e.dataTransfer.files;
                        svgFileInput.dispatchEvent(new Event('change'));
                    }
                }
            });
        }

        // Render XML to SVG File and Download
        if (btnRenderXmlToSvg || btnDownloadSvgCurrent) {
            const handleDownload = () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) {
                    showToast('Chưa có mã SVG để tải xuống!', 'warning');
                    return;
                }
                const blob = new Blob([code], { type: 'image/svg+xml;charset=utf-8' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `vector_${Date.now()}.svg`;
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
                showToast('Đã tải xuống tệp .SVG thành công!', 'success');
            };

            if (btnRenderXmlToSvg) btnRenderXmlToSvg.addEventListener('click', handleDownload);
            if (btnDownloadSvgCurrent) btnDownloadSvgCurrent.addEventListener('click', handleDownload);
        }

        // Save SVG to Downloads via Backend
        if (btnSaveSvgXmlDownloads) {
            btnSaveSvgXmlDownloads.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) {
                    showToast('Chưa có mã SVG để lưu!', 'warning');
                    return;
                }
                try {
                    showToast('Đang lưu vào thư mục Downloads...', 'info');
                    const fd = new FormData();
                    fd.append('xml_text', code);
                    fd.append('custom_name', 'vector_design.svg');
                    const resp = await fetch('/api/svg/xml-to-svg', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success') {
                        const fdSave = new FormData();
                        fdSave.append('filename', res.filename);
                        fdSave.append('custom_name', res.clean_filename);
                        const respSave = await fetch('/api/svg/save-to-downloads', { method: 'POST', body: fdSave });
                        const resSave = await respSave.json();
                        if (resSave.status === 'success') {
                            showToast(resSave.message || 'Đã lưu tệp .SVG vào Downloads!', 'success');
                        } else {
                            showToast(resSave.message || 'Lỗi lưu Downloads', 'error');
                        }
                    } else {
                        showToast(res.message || 'Lỗi tạo SVG', 'error');
                    }
                } catch (ex) {
                    showToast('Lỗi lưu: ' + ex.message, 'error');
                }
            });
        }

        // Export SVG to high-res PNG (2x)
        if (btnExportSvgPng) {
            btnExportSvgPng.addEventListener('click', () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) {
                    showToast('Chưa có mã SVG để xuất PNG!', 'warning');
                    return;
                }
                try {
                    const img = new Image();
                    const svgBlob = new Blob([code], { type: 'image/svg+xml;charset=utf-8' });
                    const url = URL.createObjectURL(svgBlob);
                    img.onload = () => {
                        const scale = 2.0;
                        const canvas = document.createElement('canvas');
                        const w = (img.naturalWidth || 800) * scale;
                        const h = (img.naturalHeight || 800) * scale;
                        canvas.width = w;
                        canvas.height = h;
                        const ctx = canvas.getContext('2d');
                        ctx.drawImage(img, 0, 0, w, h);
                        canvas.toBlob((blob) => {
                            if (!blob) return;
                            const pngUrl = URL.createObjectURL(blob);
                            const a = document.createElement('a');
                            a.href = pngUrl;
                            a.download = `vector_export_${Date.now()}.png`;
                            document.body.appendChild(a);
                            a.click();
                            document.body.removeChild(a);
                            URL.revokeObjectURL(pngUrl);
                            URL.revokeObjectURL(url);
                            showToast('Đã xuất ảnh PNG siêu nét thành công!', 'success');
                        }, 'image/png');
                    };
                    img.src = url;
                } catch (e) {
                    showToast('Lỗi xuất PNG: ' + e.message, 'error');
                }
            });
        }

        // AI Tools: Explain, Optimize, Fix, Recolor, Generate
        if (btnSvgAiExplain) {
            btnSvgAiExplain.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) {
                    showToast('Vui lòng nhập mã SVG trước khi phân tích', 'warning');
                    return;
                }
                try {
                    showToast('AI đang phân tích cấu trúc vector...', 'info');
                    const fd = new FormData();
                    fd.append('action', 'explain');
                    fd.append('svg_xml', code);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success' && res.data.explanation) {
                        if (svgAiExplainContainer) svgAiExplainContainer.classList.remove('hidden');
                        if (svgAiExplainText) {
                            // Simple markdown formatting
                            let exp = res.data.explanation
                                .replace(/### (.*)/g, '<h3>$1</h3>')
                                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                                .replace(/- (.*)/g, '<li>$1</li>');
                            svgAiExplainText.innerHTML = exp;
                        }
                        showToast('Đã phân tích xong!', 'success');
                    }
                } catch (e) {
                    showToast('Lỗi AI: ' + e.message, 'error');
                }
            });
        }

        if (btnCloseSvgAiExplain) {
            btnCloseSvgAiExplain.addEventListener('click', () => {
                if (svgAiExplainContainer) svgAiExplainContainer.classList.add('hidden');
            });
        }

        if (btnSvgAiFix) {
            btnSvgAiFix.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) return;
                try {
                    showToast('AI đang sửa lỗi cú pháp XML...', 'info');
                    const fd = new FormData();
                    fd.append('action', 'fix');
                    fd.append('svg_xml', code);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success' && res.data.fixed_xml) {
                        renderLiveSvg(res.data.fixed_xml, true);
                        showToast(res.data.message || 'Đã sửa lỗi XML thành công!', 'success');
                    }
                } catch (e) {
                    showToast('Lỗi AI: ' + e.message, 'error');
                }
            });
        }

        if (btnSvgAiRecolor) {
            btnSvgAiRecolor.addEventListener('click', async () => {
                const code = svgXmlEditor ? svgXmlEditor.value.trim() : '';
                if (!code) {
                    showToast('Chưa có mã SVG để đổi tông màu!', 'warning');
                    return;
                }
                const pal = selSvgPalette ? selSvgPalette.value : 'cyberpunk';
                try {
                    showToast('AI đang chuyển đổi bảng màu...', 'info');
                    const fd = new FormData();
                    fd.append('action', 'recolor');
                    fd.append('svg_xml', code);
                    fd.append('palette_key', pal);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success' && res.data.recolored_xml) {
                        renderLiveSvg(res.data.recolored_xml, true);
                        showToast(`Đã đổi sang tông màu: ${res.data.palette_name}!`, 'success');
                    }
                } catch (e) {
                    showToast('Lỗi đổi màu: ' + e.message, 'error');
                }
            });
        }

                // Bridge to T2I generator
        const btnGoToT2I = document.getElementById('btnGoToT2I');
        if (btnGoToT2I) {
            btnGoToT2I.addEventListener('click', () => {
                const text = svgAiPromptInput ? svgAiPromptInput.value.trim() : '';
                const genTab = document.getElementById('tabBtnGenerator');
                if (genTab) genTab.click();
                const genPromptInput = document.getElementById('genPrompt');
                if (genPromptInput && text) {
                    genPromptInput.value = text;
                }
                showToast('Đã chuyển sang Tab Tạo Ảnh AI (T2I) và nạp sẵn prompt của bạn!', 'info');
            });
        }

        // Enter key to generate SVG from prompt
        if (svgAiPromptInput) {
            svgAiPromptInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    if (btnSvgAiGenerate && !btnSvgAiGenerate.disabled) {
                        btnSvgAiGenerate.click();
                    }
                }
            });
        }

        if (btnSvgAiGenerate) {
            btnSvgAiGenerate.addEventListener('click', async () => {
                const prompt = svgAiPromptInput ? svgAiPromptInput.value.trim() : '';
                if (!prompt) {
                    showToast('Vui lòng nhập mô tả vector cần tạo!', 'warning');
                    if (svgAiPromptInput) svgAiPromptInput.focus();
                    return;
                }
                try {
                    btnSvgAiGenerate.disabled = true;
                    btnSvgAiGenerate.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang tạo...';
                    showToast(`AI đang thiết kế đồ họa vector "${prompt}"...`, 'info');

                    // Show active loading in stage viewport
                    if (svgStageContent) svgStageContent.classList.add('hidden');
                    if (svgStageEmptyPrompt) {
                        svgStageEmptyPrompt.classList.remove('hidden');
                        svgStageEmptyPrompt.innerHTML = `
                            <div class="ai-processing-ring" style="width: 70px; height: 70px; margin: 0 auto 14px;">
                                <div class="ring-spinner"></div>
                                <div class="ring-core"><i class="fa-solid fa-wand-magic-sparkles text-cyan"></i></div>
                            </div>
                            <p class="processing-title" style="font-size: 1.05rem;">AI Đang Thiết Kế Vector: "${prompt}"...</p>
                            <p class="processing-sub">Đang tính toán tọa độ Bézier, dải màu gradient và cấu trúc XML...</p>
                        `;
                    }

                    const fd = new FormData();
                    fd.append('action', 'generate');
                    fd.append('prompt', prompt);
                    const resp = await fetch('/api/svg/ai-assist', { method: 'POST', body: fd });
                    const res = await resp.json();

                    if (res.status === 'success' && res.data && res.data.svg_xml) {
                        renderLiveSvg(res.data.svg_xml, true);
                        const srcBadge = res.data.source === 'local_llm' ? 'Mô hình Local LLM' : 'Bộ Thiết Kế Vector AI';
                        showToast(`Đã tạo thành công đồ họa SVG từ "${prompt}" (${srcBadge})!`, 'success');
                    } else {
                        showToast(res.message || 'Lỗi tạo SVG', 'error');
                        if (svgStageEmptyPrompt) {
                            svgStageEmptyPrompt.innerHTML = `
                                <div class="empty-icon-circle"><i class="fa-solid fa-bezier-curve"></i></div>
                                <p class="empty-title">Chưa có mã SVG nào để hiển thị</p>
                                <p class="empty-sub">Hãy tải lên file .svg, dán mã XML hoặc bấm "Tạo SVG Bằng AI" bên trái để trải nghiệm</p>
                            `;
                        }
                    }
                } catch (e) {
                    showToast('Lỗi AI tạo SVG: ' + e.message, 'error');
                    if (svgStageEmptyPrompt) {
                        svgStageEmptyPrompt.innerHTML = `
                            <div class="empty-icon-circle"><i class="fa-solid fa-bezier-curve"></i></div>
                            <p class="empty-title">Chưa có mã SVG nào để hiển thị</p>
                            <p class="empty-sub">Hãy tải lên file .svg, dán mã XML hoặc bấm "Tạo SVG Bằng AI" bên trái để trải nghiệm</p>
                        `;
                    }
                } finally {
                    btnSvgAiGenerate.disabled = false;
                    btnSvgAiGenerate.innerHTML = '<i class="fa-solid fa-sparkles"></i> Tạo SVG';
                }
            });
        }

        // Sample SVGs
        const sampleShieldSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500" width="100%" height="100%">
  <defs>
    <linearGradient id="shieldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#00F2FE" />
      <stop offset="100%" stop-color="#4FACFE" />
    </linearGradient>
    <linearGradient id="innerGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1E3C72" />
      <stop offset="100%" stop-color="#2A5298" />
    </linearGradient>
  </defs>
  <circle cx="250" cy="250" r="180" fill="url(#shieldGrad)" opacity="0.15"/>
  <path d="M250 50 L390 100 C390 260 250 420 250 440 C250 420 110 260 110 100 Z" fill="url(#shieldGrad)" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"/>
  <path d="M250 85 L360 125 C360 250 250 380 250 395 C250 380 140 250 140 125 Z" fill="url(#innerGrad)" stroke="rgba(255,255,255,0.4)" stroke-width="3"/>
  <circle cx="250" cy="240" r="45" fill="none" stroke="#00F2FE" stroke-width="5" stroke-dasharray="10 5"/>
  <circle cx="250" cy="240" r="25" fill="#00F2FE"/>
  <path d="M230 240 L245 255 L275 225" fill="none" stroke="#0B132B" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M250 140 L250 180 M250 300 L250 340 M170 240 L200 240 M300 240 L330 240" stroke="#00F2FE" stroke-width="4" stroke-linecap="round"/>
</svg>`;

        const sampleLogoSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500" width="100%" height="100%">
  <defs>
    <linearGradient id="gradBrand" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#06B6D4" />
      <stop offset="50%" stop-color="#3B82F6" />
      <stop offset="100%" stop-color="#8B5CF6" />
    </linearGradient>
  </defs>
  <polygon points="250,50 420,150 420,350 250,450 80,350 80,150" fill="none" stroke="url(#gradBrand)" stroke-width="12" stroke-linejoin="round"/>
  <path d="M250 110 L370 180 L370 320 L250 390 L130 320 L130 180 Z" fill="rgba(59, 130, 246, 0.08)" stroke="url(#gradBrand)" stroke-width="4"/>
  <circle cx="250" cy="250" r="50" fill="url(#gradBrand)" />
  <circle cx="250" cy="250" r="25" fill="#FFFFFF" opacity="0.9" />
  <circle cx="250" cy="50" r="14" fill="#06B6D4"/>
  <circle cx="420" cy="150" r="14" fill="#3B82F6"/>
  <circle cx="420" cy="350" r="14" fill="#8B5CF6"/>
  <circle cx="250" cy="450" r="14" fill="#06B6D4"/>
  <circle cx="80" cy="350" r="14" fill="#3B82F6"/>
  <circle cx="80" cy="150" r="14" fill="#8B5CF6"/>
</svg>`;

        const sampleSparkleSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500" width="100%" height="100%">
  <defs>
    <linearGradient id="aiSparkle" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#00F2FE" />
      <stop offset="50%" stop-color="#9B51E0" />
      <stop offset="100%" stop-color="#FF007F" />
    </linearGradient>
  </defs>
  <path d="M250 50 C250 160 260 230 370 250 C260 270 250 340 250 450 C250 340 240 270 130 250 C240 230 250 160 250 50 Z" fill="url(#aiSparkle)" />
  <path d="M380 90 C380 125 385 145 420 150 C385 155 380 175 380 210 C380 175 375 155 340 150 C375 145 380 125 380 90 Z" fill="#00F2FE" opacity="0.9"/>
  <path d="M120 330 C120 355 125 370 150 375 C125 380 120 395 120 420 C120 395 115 380 90 375 C115 370 120 355 120 330 Z" fill="#FF007F" opacity="0.85"/>
  <circle cx="250" cy="250" r="24" fill="#FFFFFF"/>
</svg>`;

        if (btnSampleSvgShield) btnSampleSvgShield.addEventListener('click', () => renderLiveSvg(sampleShieldSvg, true));
        if (btnSampleSvgLogo) btnSampleSvgLogo.addEventListener('click', () => renderLiveSvg(sampleLogoSvg, true));
        if (btnSampleSvgSparkle) btnSampleSvgSparkle.addEventListener('click', () => renderLiveSvg(sampleSparkleSvg, true));

        // Default initial load sample if empty
        if (!svgXmlEditor.value.trim()) {
            renderLiveSvg(sampleShieldSvg, true);
        }

        // ----------------------------------------------------------------------
        // SUB-MODE 2: AI VECTORIZE (PNG/JPG -> .SVG VECTOR)
        // ----------------------------------------------------------------------
        const vectorDropZone = document.getElementById('vectorDropZone');
        const vectorFileInput = document.getElementById('vectorFileInput');
        const vectorDropPrompt = document.getElementById('vectorDropPrompt');
        const vectorPreviewWrapper = document.getElementById('vectorPreviewWrapper');
        const vectorThumb = document.getElementById('vectorThumb');
        const vectorFileName = document.getElementById('vectorFileName');
        const vectorFileMeta = document.getElementById('vectorFileMeta');
        const btnRemoveVectorFile = document.getElementById('btnRemoveVectorFile');
        const btnRunVectorize = document.getElementById('btnRunVectorize');

        const vectorEmptyState = document.getElementById('vectorEmptyState');
        const vectorProcessingState = document.getElementById('vectorProcessingState');
        const vectorResultWrapper = document.getElementById('vectorResultWrapper');
        const vectorStatusBadge = document.getElementById('vectorStatusBadge');

        const vectorComparisonStage = document.getElementById('vectorComparisonStage');
        const vectorImgOriginal = document.getElementById('vectorImgOriginal');
        const vectorSvgOverlay = document.getElementById('vectorSvgOverlay');
        const vectorSvgContainer = document.getElementById('vectorSvgContainer');
        const vectorSliderDivider = document.getElementById('vectorSliderDivider');
        const vectorSingleStage = document.getElementById('vectorSingleStage');
        const vectorSingleSvgContainer = document.getElementById('vectorSingleSvgContainer');

        const btnToggleCompareSlider = document.getElementById('btnToggleCompareSlider');
        const btnToggleVectorOnly = document.getElementById('btnToggleVectorOnly');

        const resPathCount = document.getElementById('resPathCount');
        const resColorCount = document.getElementById('resColorCount');
        const resSvgSize = document.getElementById('resSvgSize');
        const resDuration = document.getElementById('resDuration');
        const vectorResultPalette = document.getElementById('vectorResultPalette');

        const btnDownloadVectorSvg = document.getElementById('btnDownloadVectorSvg');
        const btnSaveVectorDownloads = document.getElementById('btnSaveVectorDownloads');
        const btnSendToXmlEditor = document.getElementById('btnSendToXmlEditor');
        const btnCopyVectorXml = document.getElementById('btnCopyVectorXml');

        const btnSampleVectorAnime = document.getElementById('btnSampleVectorAnime');
        const btnSampleVectorPortrait = document.getElementById('btnSampleVectorPortrait');
        const btnSampleVectorFrame = document.getElementById('btnSampleVectorFrame');

        const btnToggleVectorPro = document.getElementById('btnToggleVectorPro');
        const vectorProPanel = document.getElementById('vectorProPanel');
        const iconVectorProChevron = document.getElementById('iconVectorProChevron');

        const rngColorPrecision = document.getElementById('rngColorPrecision');
        const lblColorPrecision = document.getElementById('lblColorPrecision');
        const rngFilterSpeckle = document.getElementById('rngFilterSpeckle');
        const lblFilterSpeckle = document.getElementById('lblFilterSpeckle');
        const rngCornerThreshold = document.getElementById('rngCornerThreshold');
        const lblCornerThreshold = document.getElementById('lblCornerThreshold');
        const rngLengthThreshold = document.getElementById('rngLengthThreshold');
        const lblLengthThreshold = document.getElementById('lblLengthThreshold');

        // State variables for Single and Batch Vectorization
        let selectedVectorFiles = [];
        let vectorPreviewBlobUrls = [];
        let lastVectorResult = null;
        let lastVectorBatchResults = null;

        // Elements
        const vectorBatchListWrapper = document.getElementById('vectorBatchListWrapper');
        const vectorBatchSelectedCount = document.getElementById('vectorBatchSelectedCount');
        const btnClearVectorBatch = document.getElementById('btnClearVectorBatch');
        const vectorBatchFilesGrid = document.getElementById('vectorBatchFilesGrid');
        const btnAddMoreVectorFiles = document.getElementById('btnAddMoreVectorFiles');

        const vectorBatchResultsContainer = document.getElementById('vectorBatchResultsContainer');
        const vectorBatchSuccessCount = document.getElementById('vectorBatchSuccessCount');
        const btnDownloadVectorBatchZip = document.getElementById('btnDownloadVectorBatchZip');
        const btnSaveVectorBatchDownloads = document.getElementById('btnSaveVectorBatchDownloads');
        const vectorBatchResultsGrid = document.getElementById('vectorBatchResultsGrid');
        const btnBackToBatchResults = document.getElementById('btnBackToBatchResults');

        // Pro Sliders Sync
        if (rngColorPrecision && lblColorPrecision) {
            rngColorPrecision.addEventListener('input', () => lblColorPrecision.textContent = rngColorPrecision.value);
        }
        if (rngFilterSpeckle && lblFilterSpeckle) {
            rngFilterSpeckle.addEventListener('input', () => lblFilterSpeckle.textContent = rngFilterSpeckle.value);
        }
        if (rngCornerThreshold && lblCornerThreshold) {
            rngCornerThreshold.addEventListener('input', () => lblCornerThreshold.textContent = rngCornerThreshold.value);
        }
        if (rngLengthThreshold && lblLengthThreshold) {
            rngLengthThreshold.addEventListener('input', () => lblLengthThreshold.textContent = rngLengthThreshold.value);
        }

        // Toggle Pro Accordion
        if (btnToggleVectorPro && vectorProPanel) {
            btnToggleVectorPro.addEventListener('click', () => {
                const isHidden = vectorProPanel.classList.toggle('hidden');
                if (iconVectorProChevron) {
                    iconVectorProChevron.className = isHidden ? 'fa-solid fa-chevron-down' : 'fa-solid fa-chevron-up';
                }
            });
        }

        // Preset Cards Selection
        const presetCards = document.querySelectorAll('.vector-preset-card');
        presetCards.forEach(card => {
            card.addEventListener('click', () => {
                presetCards.forEach(c => c.classList.remove('active'));
                card.classList.add('active');
                const radio = card.querySelector('input[type="radio"]');
                if (radio) radio.checked = true;
            });
        });

        // Append Vector Files (Single or Multi-select)
        function appendVectorFiles(newFiles) {
            if (!newFiles || newFiles.length === 0) return;
            const validPattern = /\.(png|jpe?g|webp|bmp|tiff?|gif)$/i;
            let addedCount = 0;
            Array.from(newFiles).forEach(file => {
                if (!file) return;
                const isImg = (file.type && file.type.startsWith('image/')) || validPattern.test(file.name);
                if (!isImg) return;
                const isDup = selectedVectorFiles.some(f => f.name === file.name && f.size === file.size);
                if (!isDup) {
                    selectedVectorFiles.push(file);
                    addedCount++;
                }
            });

            if (addedCount > 0) {
                renderVectorFilesList();
                showToast(`Đã thêm ${addedCount} ảnh vào danh sách vector hóa.`, 'info');
            }
        }

        // Render File Preview Cards in Step 1
        function renderVectorFilesList() {
            // Revoke previous blob URLs
            vectorPreviewBlobUrls.forEach(url => URL.revokeObjectURL(url));
            vectorPreviewBlobUrls = [];

            const count = selectedVectorFiles.length;

            if (count === 0) {
                if (vectorDropPrompt) vectorDropPrompt.classList.remove('hidden');
                if (vectorPreviewWrapper) vectorPreviewWrapper.classList.add('hidden');
                if (vectorBatchListWrapper) vectorBatchListWrapper.classList.add('hidden');
                if (vectorFileBadge) vectorFileBadge.classList.add('hidden');
                if (btnRunVectorize) {
                    btnRunVectorize.disabled = true;
                    btnRunVectorize.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Dịch Sang .SVG Bằng AI Local Ngay';
                }
                return;
            }

            if (btnRunVectorize) btnRunVectorize.disabled = false;

            if (count === 1) {
                // Single File Mode
                const file = selectedVectorFiles[0];
                if (vectorDropPrompt) vectorDropPrompt.classList.add('hidden');
                if (vectorPreviewWrapper) vectorPreviewWrapper.classList.remove('hidden');
                if (vectorBatchListWrapper) vectorBatchListWrapper.classList.add('hidden');
                if (vectorFileBadge) {
                    vectorFileBadge.classList.remove('hidden');
                    vectorFileBadge.textContent = '1 ảnh';
                }
                if (vectorFileName) vectorFileName.textContent = file.name;
                if (vectorFileMeta) {
                    const mb = (file.size / (1024 * 1024)).toFixed(2);
                    vectorFileMeta.textContent = `${mb} MB · Đang đọc...`;
                }
                const blobUrl = URL.createObjectURL(file);
                vectorPreviewBlobUrls.push(blobUrl);
                if (vectorThumb) vectorThumb.src = blobUrl;

                const img = new Image();
                img.onload = () => {
                    if (vectorFileMeta && selectedVectorFiles.length === 1) {
                        const mb = (file.size / (1024 * 1024)).toFixed(2);
                        vectorFileMeta.textContent = `${img.naturalWidth} × ${img.naturalHeight} · ${mb} MB`;
                    }
                };
                img.src = blobUrl;

                if (btnRunVectorize) {
                    btnRunVectorize.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Dịch 1 Ảnh Sang .SVG Bằng AI Local';
                }
            } else {
                // Multi-File Batch Mode
                if (vectorDropPrompt) vectorDropPrompt.classList.add('hidden');
                if (vectorPreviewWrapper) vectorPreviewWrapper.classList.add('hidden');
                if (vectorBatchListWrapper) vectorBatchListWrapper.classList.remove('hidden');
                if (vectorFileBadge) {
                    vectorFileBadge.classList.remove('hidden');
                    vectorFileBadge.textContent = `${count} ảnh`;
                }
                if (vectorBatchSelectedCount) vectorBatchSelectedCount.textContent = count;

                if (btnRunVectorize) {
                    btnRunVectorize.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Dịch Hàng Loạt ${count} Ảnh Sang .SVG Bằng AI Local`;
                }

                if (vectorBatchFilesGrid) {
                    vectorBatchFilesGrid.innerHTML = '';
                    selectedVectorFiles.forEach((file, idx) => {
                        const blobUrl = URL.createObjectURL(file);
                        vectorPreviewBlobUrls.push(blobUrl);

                        const card = document.createElement('div');
                        card.className = 'batch-file-card';

                        const sizeText = file.size > 1024 * 1024
                            ? `${(file.size / (1024 * 1024)).toFixed(1)} MB`
                            : `${Math.round(file.size / 1024)} KB`;

                        card.innerHTML = `
                            <img src="${blobUrl}" alt="${file.name}" class="batch-file-thumb">
                            <div class="batch-file-name" title="${file.name}">${file.name}</div>
                            <div class="batch-file-meta">
                                <span>#${idx + 1}</span>
                                <span>${sizeText}</span>
                            </div>
                            <button type="button" class="btn-remove-batch-item" title="Xóa ảnh này" data-index="${idx}">
                                <i class="fa-solid fa-xmark"></i>
                            </button>
                        `;

                        const removeBtn = card.querySelector('.btn-remove-batch-item');
                        if (removeBtn) {
                            removeBtn.addEventListener('click', (e) => {
                                e.stopPropagation();
                                selectedVectorFiles.splice(idx, 1);
                                renderVectorFilesList();
                            });
                        }

                        vectorBatchFilesGrid.appendChild(card);
                    });
                }
            }
        }

        // Remove Single File
        if (btnRemoveVectorFile) {
            btnRemoveVectorFile.addEventListener('click', (e) => {
                e.stopPropagation();
                selectedVectorFiles = [];
                renderVectorFilesList();
                if (vectorFileInput) vectorFileInput.value = '';
            });
        }

        // Clear All Batch Files
        if (btnClearVectorBatch) {
            btnClearVectorBatch.addEventListener('click', (e) => {
                e.stopPropagation();
                selectedVectorFiles = [];
                renderVectorFilesList();
                if (vectorFileInput) vectorFileInput.value = '';
                showToast('Đã xóa tất cả ảnh đã chọn.');
            });
        }

        // Add More Files Button
        if (btnAddMoreVectorFiles) {
            btnAddMoreVectorFiles.addEventListener('click', () => {
                if (vectorFileInput) vectorFileInput.click();
            });
        }

        // Input change listener
        if (vectorFileInput) {
            vectorFileInput.addEventListener('change', (e) => {
                const files = e.target.files;
                if (files && files.length > 0) {
                    const allSvg = Array.from(files).every(f => f.name.toLowerCase().endsWith('.svg') || f.type === 'image/svg+xml');
                    if (allSvg) {
                        processImportedSvgFiles(files);
                        vectorFileInput.value = '';
                        return;
                    }
                    appendVectorFiles(files);
                }
                vectorFileInput.value = '';
            });
        }

        // Drag & Drop listener
        if (vectorDropZone) {
            vectorDropZone.addEventListener('click', (e) => {
                if (e.target.closest('.btn-remove-file') || e.target.closest('.btn-remove-batch-item') || e.target.closest('.btn-clear-batch') || e.target.closest('.btn-add-more-files')) {
                    return;
                }
                if (vectorFileInput) vectorFileInput.click();
            });
            vectorDropZone.addEventListener('dragover', (e) => {
                e.preventDefault();
                vectorDropZone.classList.add('drag-over');
            });
            vectorDropZone.addEventListener('dragleave', () => vectorDropZone.classList.remove('drag-over'));
            vectorDropZone.addEventListener('drop', (e) => {
                e.preventDefault();
                vectorDropZone.classList.remove('drag-over');
                if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                    const allSvg = Array.from(e.dataTransfer.files).every(f => f.name.toLowerCase().endsWith('.svg') || f.type === 'image/svg+xml');
                    if (allSvg) {
                        processImportedSvgFiles(e.dataTransfer.files);
                        return;
                    }
                    appendVectorFiles(e.dataTransfer.files);
                }
            });
        }

        // Paste Ctrl+V listener
        window.addEventListener('paste', (e) => {
            const activeTab = document.querySelector('.nav-main-tab.active');
            if (!activeTab || activeTab.id !== 'tabBtnSvgStudio') return;
            const items = (e.clipboardData || e.originalEvent.clipboardData).items;
            for (let item of items) {
                if (item.kind === 'file' && item.type.startsWith('image/')) {
                    const blob = item.getAsFile();
                    if (blob) {
                        const file = new File([blob], `pasted_image_${Date.now()}.png`, { type: blob.type });
                        appendVectorFiles([file]);
                        showToast('Đã dán ảnh từ clipboard!', 'info');
                    }
                    break;
                }
            }
        });

        // Sample Loader
        async function loadSampleForVector(samplePath, sampleName) {
            try {
                showToast(`Đang tải ảnh mẫu: ${sampleName}...`, 'info');
                const resp = await fetch(samplePath);
                const blob = await resp.blob();
                const file = new File([blob], sampleName, { type: blob.type || 'image/jpeg' });
                appendVectorFiles([file]);
            } catch (err) {
                showToast('Lỗi nạp ảnh mẫu: ' + err.message, 'error');
            }
        }

        if (btnSampleVectorAnime) {
            btnSampleVectorAnime.addEventListener('click', () => loadSampleForVector('/static/samples/sample_anime_lowres.jpg', 'sample_anime.jpg'));
        }
        if (btnSampleVectorPortrait) {
            btnSampleVectorPortrait.addEventListener('click', () => loadSampleForVector('/static/samples/sample_portrait_lowres.jpg', 'sample_portrait.jpg'));
        }
        if (btnSampleVectorFrame) {
            btnSampleVectorFrame.addEventListener('click', () => loadSampleForVector('/static/samples/sample_coordinates_frame.png', 'sample_frame.png'));
        }

        // Run Vectorization (Single or Batch)
        if (btnRunVectorize) {
            btnRunVectorize.addEventListener('click', async () => {
                if (!selectedVectorFiles || selectedVectorFiles.length === 0) {
                    showToast('Vui lòng chọn hoặc tải lên ít nhất một ảnh để vector hóa!', 'warning');
                    return;
                }

                const selPresetEl = document.querySelector('input[name="vectorPreset"]:checked');
                const preset = selPresetEl ? selPresetEl.value : 'fidelity';
                const aiBoost = document.getElementById('chkVectorAiBoost') ? document.getElementById('chkVectorAiBoost').checked : true;
                const maxRes = document.getElementById('chkVectorMaxRes') ? document.getElementById('chkVectorMaxRes').checked : true;

                const fd = new FormData();
                selectedVectorFiles.forEach(file => {
                    fd.append('images', file);
                });
                fd.append('preset', preset);
                fd.append('ai_line_boost', aiBoost ? 'true' : 'false');
                fd.append('max_dimension', maxRes ? '4000' : '1920');

                // Custom parameters if pro panel was used
                if (rngColorPrecision) fd.append('color_precision', rngColorPrecision.value);
                if (rngFilterSpeckle) fd.append('filter_speckle', rngFilterSpeckle.value);
                if (rngCornerThreshold) fd.append('corner_threshold', rngCornerThreshold.value);
                if (rngLengthThreshold) fd.append('length_threshold', rngLengthThreshold.value);
                const modeSelect = document.getElementById('selVectorMode');
                if (modeSelect) fd.append('mode', modeSelect.value);

                // UI Transition
                if (vectorEmptyState) vectorEmptyState.classList.add('hidden');
                if (vectorResultWrapper) vectorResultWrapper.classList.add('hidden');
                if (vectorBatchResultsContainer) vectorBatchResultsContainer.classList.add('hidden');
                if (vectorProcessingState) vectorProcessingState.classList.remove('hidden');

                const totalFiles = selectedVectorFiles.length;
                if (vectorProcessingStatus) {
                    if (totalFiles > 1) {
                        vectorProcessingStatus.textContent = `AI đang vector hóa hàng loạt ${totalFiles} ảnh bằng thuật toán Bézier Splines...`;
                    } else {
                        vectorProcessingStatus.textContent = 'Đang lọc nhiễu đường biên & khớp đường cong Bézier spline...';
                    }
                }

                if (vectorStatusBadge) {
                    vectorStatusBadge.className = 'preview-badge badge-processing';
                    vectorStatusBadge.textContent = totalFiles > 1 ? `Đang xử lý ${totalFiles} ảnh...` : 'AI Đang Vector Hóa...';
                }
                btnRunVectorize.disabled = true;

                try {
                    const resp = await fetch('/api/svg/vectorize', { method: 'POST', body: fd });
                    const res = await resp.json();

                    if (res.status === 'success') {
                        if (res.batch && res.results && res.results.length > 0) {
                            // Multi-file batch results
                            lastVectorBatchResults = res;
                            displayBatchVectorResults(res);
                            showToast(`Đã dịch thành công hàng loạt ${res.count} ảnh sang định dạng SVG!`, 'success');
                        } else if (res.data) {
                            // Single file result
                            lastVectorResult = res.data;
                            if (btnBackToBatchResults) btnBackToBatchResults.classList.add('hidden');
                            displayVectorResult(res.data);
                            showToast(`Vector hóa hoàn tất! Tạo được ${res.data.stats.path_count.toLocaleString()} đường Bézier trong ${res.data.stats.duration_sec}s.`, 'success');
                        }
                    } else {
                        showToast(res.message || 'Lỗi khi vector hóa ảnh', 'error');
                        if (vectorEmptyState) vectorEmptyState.classList.remove('hidden');
                        if (vectorStatusBadge) {
                            vectorStatusBadge.className = 'preview-badge badge-error';
                            vectorStatusBadge.textContent = 'Thất bại';
                        }
                    }
                } catch (err) {
                    showToast('Lỗi kết nối máy chủ: ' + err.message, 'error');
                    if (vectorEmptyState) vectorEmptyState.classList.remove('hidden');
                    if (vectorStatusBadge) {
                        vectorStatusBadge.className = 'preview-badge badge-error';
                        vectorStatusBadge.textContent = 'Lỗi';
                    }
                } finally {
                    if (vectorProcessingState) vectorProcessingState.classList.add('hidden');
                    btnRunVectorize.disabled = false;
                }
            });
        }

        // State variables for interactive Vector Recolor Studio
        let originalVectorSvgContent = '';
        let currentVectorSvgContent = '';
        let activeColorReplacements = {}; // originalHex -> newHex

        const btnResetVectorColors = document.getElementById('btnResetVectorColors');
        const btnToggleRecolorPanel = document.getElementById('btnToggleRecolorPanel');
        const vectorRecolorToolsPanel = document.getElementById('vectorRecolorToolsPanel');
        const selVectorRecolorPalette = document.getElementById('selVectorRecolorPalette');
        const btnApplyVectorPalette = document.getElementById('btnApplyVectorPalette');
        const pickerSingleTint = document.getElementById('pickerSingleTint');
        const btnApplySingleTint = document.getElementById('btnApplySingleTint');
        const vectorColorEditStatus = document.getElementById('vectorColorEditStatus');
        const lblToggleRecolor = document.getElementById('lblToggleRecolor');
        const tintChips = document.querySelectorAll('.btn-tint-chip');
        const chkSmartColorTolerance = document.getElementById('chkSmartColorTolerance');
        const btnTogglePaintBucket = document.getElementById('btnTogglePaintBucket');
        const lblPaintBucketStatus = document.getElementById('lblPaintBucketStatus');
        const paintBucketControls = document.getElementById('paintBucketControls');
        const pickerPaintBucketColor = document.getElementById('pickerPaintBucketColor');
        const btnUndoPaintBucket = document.getElementById('btnUndoPaintBucket');
        const paintChips = document.querySelectorAll('.btn-paint-chip');
        const btnApplyAutoColorize = document.getElementById('btnApplyAutoColorize');
        const selAutoColorizeTheme = document.getElementById('selAutoColorizeTheme');

        let isPaintBucketActive = false;
        let paintBucketUndoStack = [];

        // Helper Color Normalizer (Supports Hex with/without #, 3/6/8-digit, rgb, rgba, hsl, named colors)
        function normalizeAnyColorToHex(str) {
            if (!str || typeof str !== 'string') return null;
            let val = str.trim();
            if (!val) return null;
            
            // Bare hex without '#'
            if (/^[0-9a-fA-F]{3}$/i.test(val)) {
                return '#' + val.split('').map(c => c + c).join('').toUpperCase();
            }
            if (/^[0-9a-fA-F]{6}$/i.test(val)) {
                return ('#' + val).toUpperCase();
            }
            if (/^[0-9a-fA-F]{8}$/i.test(val)) {
                return ('#' + val.substring(0, 6)).toUpperCase();
            }
            // Hex with '#'
            if (/^#[0-9a-fA-F]{3}$/i.test(val)) {
                const c = val.slice(1);
                return '#' + c.split('').map(x => x + x).join('').toUpperCase();
            }
            if (/^#[0-9a-fA-F]{6}$/i.test(val)) {
                return val.toUpperCase();
            }
            if (/^#[0-9a-fA-F]{8}$/i.test(val)) {
                return val.substring(0, 7).toUpperCase();
            }
            // rgb, rgba, hsl, or named colors (red, cyan, etc.)
            try {
                const dummy = document.createElement('div');
                dummy.style.color = val;
                document.body.appendChild(dummy);
                const computed = window.getComputedStyle(dummy).color;
                document.body.removeChild(dummy);
                if (computed) {
                    const m = computed.match(/^rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
                    if (m) {
                        const r = parseInt(m[1], 10).toString(16).padStart(2, '0');
                        const g = parseInt(m[2], 10).toString(16).padStart(2, '0');
                        const b = parseInt(m[3], 10).toString(16).padStart(2, '0');
                        return (`#${r}${g}${b}`).toUpperCase();
                    }
                }
            } catch (err) {
                console.warn('normalizeAnyColorToHex error:', err);
            }
            return null;
        }

        // Helper Color Utilities
        function hexToRgb(hex) {
            if (!hex) return { r: 0, g: 0, b: 0 };
            let h = hex.replace('#', '').trim();
            if (h.length === 3) {
                h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
            }
            return {
                r: parseInt(h.substring(0, 2), 16) || 0,
                g: parseInt(h.substring(2, 4), 16) || 0,
                b: parseInt(h.substring(4, 6), 16) || 0
            };
        }

        function getHexLuminance(hex) {
            const { r, g, b } = hexToRgb(hex);
            return 0.299 * r + 0.587 * g + 0.114 * b;
        }

        function getColorDistance(h1, h2) {
            const c1 = hexToRgb(h1);
            const c2 = hexToRgb(h2);
            return Math.sqrt((c1.r - c2.r) ** 2 + (c1.g - c2.g) ** 2 + (c1.b - c2.b) ** 2);
        }

        function getAllSvgHexColors(svgXml) {
            if (!svgXml) return [];
            const matches = svgXml.match(/#[0-9a-fA-F]{6}\b/g) || [];
            const set = new Set();
            matches.forEach(c => set.add(c.toUpperCase()));
            return Array.from(set);
        }

        // SVG ViewBox & Responsive Scaling Normalizer
        function ensureSvgViewBox(svgXml) {
            if (!svgXml || typeof svgXml !== 'string') return svgXml;
            if (!svgXml.includes('<svg')) return svgXml;

            if (/\bviewBox\s*=/i.test(svgXml)) {
                return svgXml.replace(/<svg\b([^>]*)>/i, (match, attrs) => {
                    let clean = attrs.replace(/\bwidth\s*=\s*["'][^"']*["']/gi, '')
                                     .replace(/\bheight\s*=\s*["'][^"']*["']/gi, '');
                    if (!/\bpreserveAspectRatio\s*=/i.test(clean)) {
                        clean += ' preserveAspectRatio="xMidYMid meet"';
                    }
                    return `<svg width="100%" height="100%" ${clean.trim()}>`;
                });
            }

            const wMatch = svgXml.match(/\bwidth\s*=\s*["']([0-9.]+)(?:px)?["']/i);
            const hMatch = svgXml.match(/\bheight\s*=\s*["']([0-9.]+)(?:px)?["']/i);
            const w = wMatch ? wMatch[1] : '800';
            const h = hMatch ? hMatch[1] : '600';

            return svgXml.replace(/<svg\b([^>]*)>/i, (match, attrs) => {
                let clean = attrs.replace(/\bwidth\s*=\s*["'][^"']*["']/gi, '')
                                 .replace(/\bheight\s*=\s*["'][^"']*["']/gi, '')
                                 .replace(/\bviewBox\s*=\s*["'][^"']*["']/gi, '');
                return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" ${clean.trim()}>`;
            });
        }

        // State variables for Direct On-Image Region Recolor & Popover
        let activeSelectedPath = null;
        let activeBoxSelectedPaths = [];
        let isBoxSelectMode = false;
        let justFinishedBoxSelect = false;
        const svgDirectColorPopover = document.getElementById('svgDirectColorPopover');
        const popoverRegionTitle = document.getElementById('popoverRegionTitle');
        const popoverPartBadge = document.getElementById('popoverPartBadge');
        const popoverNativeColor = document.getElementById('popoverNativeColor');
        const popoverHexCode = document.getElementById('popoverHexCode');
        const btnPopoverClose = document.getElementById('btnPopoverClose');
        const popoverChips = document.querySelectorAll('.btn-popover-chip');
        const popoverHexInput = document.getElementById('popoverHexInput');
        const btnPopoverPasteClipboard = document.getElementById('btnPopoverPasteClipboard');
        const btnPopoverApplyCustomHex = document.getElementById('btnPopoverApplyCustomHex');
        const btnPopoverModeStroke = document.getElementById('btnPopoverModeStroke');
        const btnPopoverModeFill = document.getElementById('btnPopoverModeFill');
        const btnPopoverModeBoth = document.getElementById('btnPopoverModeBoth');
        let currentPopoverTargetMode = 'stroke'; // 'stroke' | 'fill' | 'both'

        function setPopoverTargetMode(mode) {
            currentPopoverTargetMode = mode;
            const items = [
                { el: btnPopoverModeStroke, m: 'stroke' },
                { el: btnPopoverModeFill, m: 'fill' },
                { el: btnPopoverModeBoth, m: 'both' }
            ];
            items.forEach(({ el, m }) => {
                if (!el) return;
                if (m === mode) {
                    el.classList.add('active');
                    el.style.background = '#06b6d4';
                    el.style.color = '#020617';
                    el.style.fontWeight = '700';
                } else {
                    el.classList.remove('active');
                    el.style.background = 'transparent';
                    el.style.color = '#94a3b8';
                    el.style.fontWeight = '600';
                }
            });

            if (popoverPartBadge) {
                if (mode === 'stroke') popoverPartBadge.textContent = 'Nét vẽ';
                else if (mode === 'fill') popoverPartBadge.textContent = 'Màu ruột';
                else popoverPartBadge.textContent = 'Nét & Ruột';
            }

            if (activeSelectedPath) {
                let targetColor = '#FACC15';
                if (mode === 'stroke') {
                    targetColor = activeSelectedPath.getAttribute('stroke') || activeSelectedPath.style.stroke || '#FACC15';
                } else if (mode === 'fill') {
                    targetColor = activeSelectedPath.getAttribute('fill') || activeSelectedPath.style.fill || '#FACC15';
                } else {
                    targetColor = activeSelectedPath.getAttribute('stroke') || activeSelectedPath.getAttribute('fill') || '#FACC15';
                }
                const norm = normalizeAnyColorToHex(targetColor) || (targetColor.startsWith('#') && targetColor.length === 7 ? targetColor : '#FACC15');
                if (popoverNativeColor) popoverNativeColor.value = norm;
                if (popoverHexCode) popoverHexCode.textContent = norm;
                if (popoverHexInput) popoverHexInput.value = norm;
            }
        }

        if (btnPopoverModeStroke) {
            btnPopoverModeStroke.addEventListener('click', () => setPopoverTargetMode('stroke'));
        }
        if (btnPopoverModeFill) {
            btnPopoverModeFill.addEventListener('click', () => setPopoverTargetMode('fill'));
        }
        if (btnPopoverModeBoth) {
            btnPopoverModeBoth.addEventListener('click', () => setPopoverTargetMode('both'));
        }

        function hideDirectColorPopover() {
            if (svgDirectColorPopover) svgDirectColorPopover.classList.add('hidden');
            if (activeSelectedPath) {
                activeSelectedPath.classList.remove('vector-path-active-target');
                activeSelectedPath = null;
            }
            if (activeBoxSelectedPaths.length > 0) {
                activeBoxSelectedPaths.forEach(el => el.classList.remove('vector-path-active-target'));
                activeBoxSelectedPaths = [];
            }
            if (btnPopoverDeletePath) {
                btnPopoverDeletePath.innerHTML = '<i class="fa-solid fa-trash-can"></i> Xóa Nét Này (Del)';
            }
        }

        if (btnPopoverClose) {
            btnPopoverClose.addEventListener('click', hideDirectColorPopover);
        }

        // Apply color from popover directly to the selected element (or box-selected batch)
        function applyPopoverColor(newColor) {
            const targets = activeBoxSelectedPaths.length > 0
                ? activeBoxSelectedPaths
                : (activeSelectedPath ? [activeSelectedPath] : []);
            if (targets.length === 0 || !newColor) return;
            const hex = newColor.toUpperCase();

            // Save undo (single step for single or batch)
            if (currentVectorSvgContent) {
                paintBucketUndoStack.push(currentVectorSvgContent);
                if (btnUndoPaintBucket) btnUndoPaintBucket.classList.remove('hidden');
            }

            targets.forEach((el) => {
                if (currentPopoverTargetMode === 'stroke') {
                    el.setAttribute('stroke', hex);
                    el.style.stroke = hex;
                    el.setAttribute('fill', 'none');
                    el.style.fill = 'none';
                } else if (currentPopoverTargetMode === 'fill') {
                    el.setAttribute('fill', hex);
                    el.style.fill = hex;
                } else { // 'both'
                    el.setAttribute('fill', hex);
                    el.setAttribute('stroke', hex);
                    el.style.fill = hex;
                    el.style.stroke = hex;
                }
            });

            const firstEl = targets[0];
            const partName = targets.length > 1
                ? `${targets.length} nét trong vùng chọn`
                : (firstEl.getAttribute('data-part') || (currentPopoverTargetMode === 'stroke' ? 'Nét vẽ' : 'Vùng vector'));

            // Sync SVG in DOM
            const container = firstEl.closest('.vector-rendered-container') || firstEl.closest('#vectorSingleSvgContainer');
            if (container) {
                const svgEl = container.querySelector('svg');
                if (svgEl) {
                    const serializer = new XMLSerializer();
                    currentVectorSvgContent = serializer.serializeToString(svgEl);
                    if (lastVectorResult) lastVectorResult.svg_content = currentVectorSvgContent;

                    const otherContainer = container === vectorSvgContainer ? vectorSingleSvgContainer : vectorSvgContainer;
                    if (otherContainer) otherContainer.innerHTML = currentVectorSvgContent;

                    if (btnDownloadVectorSvg) {
                        const blob = new Blob([currentVectorSvgContent], { type: 'image/svg+xml;charset=utf-8' });
                        btnDownloadVectorSvg.href = URL.createObjectURL(blob);
                    }

                    renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                }
            }

            if (popoverHexCode) popoverHexCode.textContent = hex;
            if (popoverNativeColor) popoverNativeColor.value = hex;
            if (popoverHexInput) popoverHexInput.value = hex;
            showToast(`Đã đổi màu ${hex} cho ${partName}!`, 'success');
        }

        if (popoverNativeColor) {
            popoverNativeColor.addEventListener('input', (e) => applyPopoverColor(e.target.value));
            popoverNativeColor.addEventListener('change', (e) => applyPopoverColor(e.target.value));
        }

        if (popoverChips) {
            popoverChips.forEach(chip => {
                chip.addEventListener('click', () => {
                    const c = chip.getAttribute('data-color');
                    if (c) applyPopoverColor(c);
                });
            });
        }

        // Custom Hex Paste & Apply in Direct Color Popover
        if (btnPopoverPasteClipboard && popoverHexInput) {
            btnPopoverPasteClipboard.addEventListener('click', async () => {
                try {
                    const text = await navigator.clipboard.readText();
                    if (text) {
                        popoverHexInput.value = text.trim();
                        const normalized = normalizeAnyColorToHex(text);
                        if (normalized) {
                            if (popoverNativeColor) popoverNativeColor.value = normalized;
                            applyPopoverColor(normalized);
                        } else {
                            showToast('Mã màu từ clipboard không hợp lệ!', 'warning');
                        }
                    }
                } catch (err) {
                    popoverHexInput.focus();
                    showToast('Vui lòng dán trực tiếp mã màu vào ô nhập!', 'info');
                }
            });
        }

        if (btnPopoverApplyCustomHex && popoverHexInput) {
            btnPopoverApplyCustomHex.addEventListener('click', () => {
                const val = popoverHexInput.value;
                const normalized = normalizeAnyColorToHex(val);
                if (normalized) {
                    if (popoverNativeColor) popoverNativeColor.value = normalized;
                    applyPopoverColor(normalized);
                } else {
                    showToast('Mã màu không hợp lệ! Vui lòng nhập mã Hex (vd: #FF5722) hoặc rgb()', 'warning');
                }
            });
            popoverHexInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    btnPopoverApplyCustomHex.click();
                }
            });
        }

        const btnPopoverDeletePath = document.getElementById('btnPopoverDeletePath');
        const btnToggleEraserMode = document.getElementById('btnToggleEraserMode');
        const eraserBtnText = document.getElementById('eraserBtnText');
        const btnToggleBoxSelectMode = document.getElementById('btnToggleBoxSelectMode');
        const boxSelectBtnText = document.getElementById('boxSelectBtnText');
        const svgBoxSelectMarquee = document.getElementById('svgBoxSelectMarquee');
        let isEraserMode = false;

        function deleteBoxSelectedElements() {
            if (activeBoxSelectedPaths.length === 0) return;

            if (currentVectorSvgContent) {
                paintBucketUndoStack.push(currentVectorSvgContent);
                if (btnUndoPaintBucket) btnUndoPaintBucket.classList.remove('hidden');
            }

            const count = activeBoxSelectedPaths.length;
            const firstEl = activeBoxSelectedPaths[0];
            const container = firstEl.closest('.vector-rendered-container') || firstEl.closest('#vectorSingleSvgContainer');

            activeBoxSelectedPaths.forEach(el => el.remove());
            activeBoxSelectedPaths = [];
            activeSelectedPath = null;
            hideDirectColorPopover();

            if (container) {
                const svgEl = container.querySelector('svg');
                if (svgEl) {
                    const serializer = new XMLSerializer();
                    currentVectorSvgContent = serializer.serializeToString(svgEl);
                    if (lastVectorResult) {
                        lastVectorResult.svg_content = currentVectorSvgContent;
                        if (lastVectorResult.stats) {
                            const remainingPaths = svgEl.querySelectorAll('path').length;
                            lastVectorResult.stats.path_count = remainingPaths;
                            if (resPathCount) resPathCount.textContent = remainingPaths.toLocaleString();
                        }
                    }

                    const otherContainer = container === vectorSvgContainer ? vectorSingleSvgContainer : vectorSvgContainer;
                    if (otherContainer) otherContainer.innerHTML = currentVectorSvgContent;

                    if (btnDownloadVectorSvg) {
                        const blob = new Blob([currentVectorSvgContent], { type: 'image/svg+xml;charset=utf-8' });
                        btnDownloadVectorSvg.href = URL.createObjectURL(blob);
                    }

                    renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                }
            }

            showToast(`Đã xóa ${count} nét trong vùng chọn! Bấm Ctrl+Z hoặc 'Hoàn Tác' để khôi phục.`, 'info');
        }

        function deleteTargetElement(target) {
            if (!target) return;

            // Push undo state
            if (currentVectorSvgContent) {
                paintBucketUndoStack.push(currentVectorSvgContent);
                if (btnUndoPaintBucket) btnUndoPaintBucket.classList.remove('hidden');
            }

            const container = target.closest('.vector-rendered-container') || target.closest('#vectorSingleSvgContainer');
            const partName = target.getAttribute('data-part') || 'nét vẽ';

            // Remove element from DOM
            target.remove();
            activeSelectedPath = null;
            hideDirectColorPopover();

            // Re-serialize SVG XML
            if (container) {
                const svgEl = container.querySelector('svg');
                if (svgEl) {
                    const serializer = new XMLSerializer();
                    currentVectorSvgContent = serializer.serializeToString(svgEl);
                    if (lastVectorResult) {
                        lastVectorResult.svg_content = currentVectorSvgContent;
                        if (lastVectorResult.stats) {
                            const remainingPaths = svgEl.querySelectorAll('path').length;
                            lastVectorResult.stats.path_count = remainingPaths;
                            if (resPathCount) resPathCount.textContent = remainingPaths.toLocaleString();
                        }
                    }

                    const otherContainer = container === vectorSvgContainer ? vectorSingleSvgContainer : vectorSvgContainer;
                    if (otherContainer) otherContainer.innerHTML = currentVectorSvgContent;

                    if (btnDownloadVectorSvg) {
                        const blob = new Blob([currentVectorSvgContent], { type: 'image/svg+xml;charset=utf-8' });
                        btnDownloadVectorSvg.href = URL.createObjectURL(blob);
                    }

                    renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                }
            }

            showToast(`Đã xóa 1 ${partName}! Bấm phím Ctrl+Z hoặc 'Hoàn Tác' để khôi phục.`, 'info');
        }

        if (btnPopoverDeletePath) {
            btnPopoverDeletePath.addEventListener('click', () => {
                if (activeBoxSelectedPaths.length > 0) {
                    deleteBoxSelectedElements();
                } else if (activeSelectedPath) {
                    deleteTargetElement(activeSelectedPath);
                }
            });
        }

        function setBoxSelectMode(enabled) {
            isBoxSelectMode = enabled;
            if (isBoxSelectMode) {
                if (isEraserMode) {
                    isEraserMode = false;
                    if (btnToggleEraserMode) btnToggleEraserMode.classList.remove('btn-eraser-active');
                    if (eraserBtnText) eraserBtnText.textContent = 'Bút Tẩy Nét';
                    if (vectorComparisonStage) vectorComparisonStage.classList.remove('eraser-mode-active');
                    if (vectorSingleStage) vectorSingleStage.classList.remove('eraser-mode-active');
                }
                if (btnToggleBoxSelectMode) btnToggleBoxSelectMode.classList.add('btn-box-select-active');
                if (boxSelectBtnText) boxSelectBtnText.textContent = 'Đang Quét Vùng (Kéo chuột)';
                if (vectorComparisonStage) vectorComparisonStage.classList.add('box-select-mode-active');
                if (vectorSingleStage) vectorSingleStage.classList.add('box-select-mode-active');
                hideDirectColorPopover();
                showToast('🔲 Chế độ Quét Vùng ĐANG BẬT: Giữ chuột trái và kéo khoanh vùng trên ảnh để đổi màu hoặc xóa hàng loạt nét!', 'info');
            } else {
                if (btnToggleBoxSelectMode) btnToggleBoxSelectMode.classList.remove('btn-box-select-active');
                if (boxSelectBtnText) boxSelectBtnText.textContent = 'Quét Vùng';
                if (vectorComparisonStage) vectorComparisonStage.classList.remove('box-select-mode-active');
                if (vectorSingleStage) vectorSingleStage.classList.remove('box-select-mode-active');
                if (svgBoxSelectMarquee) svgBoxSelectMarquee.classList.add('hidden');
            }
        }

        if (btnToggleBoxSelectMode) {
            btnToggleBoxSelectMode.addEventListener('click', () => {
                setBoxSelectMode(!isBoxSelectMode);
                if (!isBoxSelectMode) {
                    showToast('Đã tắt Quét Vùng. Trở về chế độ chọn từng nét.', 'info');
                }
            });
        }

        // Marquee Box-Select Mouse Handlers
        function initBoxSelectOnStage(stageEl, getSvgContainer) {
            if (!stageEl || stageEl._hasBoxSelectHandler) return;
            stageEl._hasBoxSelectHandler = true;

            if (svgBoxSelectMarquee && svgBoxSelectMarquee.parentElement !== document.body) {
                document.body.appendChild(svgBoxSelectMarquee);
            }

            let isMarqueeDragging = false;
            let startX = 0;
            let startY = 0;

            stageEl.addEventListener('mousedown', (e) => {
                if (!isBoxSelectMode || e.button !== 0) return;
                e.preventDefault();
                e.stopPropagation();

                isMarqueeDragging = true;
                startX = e.clientX;
                startY = e.clientY;
                hideDirectColorPopover();

                if (svgBoxSelectMarquee) {
                    svgBoxSelectMarquee.style.left = `${startX}px`;
                    svgBoxSelectMarquee.style.top = `${startY}px`;
                    svgBoxSelectMarquee.style.width = '0px';
                    svgBoxSelectMarquee.style.height = '0px';
                    svgBoxSelectMarquee.classList.remove('hidden');
                }
            }, true);

            window.addEventListener('mousemove', (e) => {
                if (!isMarqueeDragging || !svgBoxSelectMarquee) return;
                const x = Math.min(startX, e.clientX);
                const y = Math.min(startY, e.clientY);
                const w = Math.abs(e.clientX - startX);
                const h = Math.abs(e.clientY - startY);
                svgBoxSelectMarquee.style.left = `${x}px`;
                svgBoxSelectMarquee.style.top = `${y}px`;
                svgBoxSelectMarquee.style.width = `${w}px`;
                svgBoxSelectMarquee.style.height = `${h}px`;
            });

            window.addEventListener('mouseup', (e) => {
                if (!isMarqueeDragging) return;
                isMarqueeDragging = false;
                if (svgBoxSelectMarquee) svgBoxSelectMarquee.classList.add('hidden');

                const selLeft = Math.min(startX, e.clientX);
                const selTop = Math.min(startY, e.clientY);
                const selRight = Math.max(startX, e.clientX);
                const selBottom = Math.max(startY, e.clientY);
                const selW = selRight - selLeft;
                const selH = selBottom - selTop;

                if (selW < 6 && selH < 6) return;

                justFinishedBoxSelect = true;
                setTimeout(() => { justFinishedBoxSelect = false; }, 60);

                const container = getSvgContainer();
                const svgEl = container ? container.querySelector('svg') : null;
                if (!svgEl) return;

                const selArea = selW * selH;
                const candidates = svgEl.querySelectorAll('path, circle, polygon, rect, line, polyline, ellipse');
                const matched = [];
                candidates.forEach((el) => {
                    const r = el.getBoundingClientRect();
                    if (r.width <= 0 && r.height <= 0) return;

                    const overlapW = Math.max(0, Math.min(r.right, selRight) - Math.max(r.left, selLeft));
                    const overlapH = Math.max(0, Math.min(r.bottom, selBottom) - Math.max(r.top, selTop));
                    if (overlapW <= 0 || overlapH <= 0) return;

                    const elArea = Math.max(1, r.width * r.height);
                    const overlapArea = overlapW * overlapH;
                    const cx = (r.left + r.right) / 2;
                    const cy = (r.top + r.bottom) / 2;
                    const centerInside = (cx >= selLeft && cx <= selRight && cy >= selTop && cy <= selBottom);
                    const mostlyInside = (overlapArea / elArea) >= 0.45;

                    // Select only elements that are mostly inside the marquee, or whose center is inside and aren't giant outer layers
                    if (mostlyInside || (centerInside && elArea <= selArea * 4)) {
                        matched.push(el);
                    }
                });

                if (matched.length === 0) {
                    showToast('Không tìm thấy nét vector nào trong vùng vừa quét.', 'warning');
                    return;
                }

                activeBoxSelectedPaths = matched;
                matched.forEach(el => el.classList.add('vector-path-active-target'));

                const firstEl = matched[0];
                const rawFill = (firstEl.getAttribute('fill') || firstEl.style.fill || '').trim();
                const rawStroke = (firstEl.getAttribute('stroke') || firstEl.style.stroke || '').trim();
                const isNoneFill = !rawFill || rawFill === 'none' || rawFill === 'transparent';
                const detectedMode = isNoneFill ? 'stroke' : (rawStroke && rawStroke !== 'none' ? 'both' : 'fill');
                setPopoverTargetMode(detectedMode);

                const sampleColor = normalizeAnyColorToHex(detectedMode === 'stroke' ? rawStroke : rawFill) || '#FACC15';
                if (popoverRegionTitle) {
                    popoverRegionTitle.innerHTML = `<i class="fa-solid fa-object-group text-cyan"></i> Đã chọn: <strong>${matched.length} nét</strong>`;
                }
                if (popoverNativeColor) popoverNativeColor.value = sampleColor;
                if (popoverHexCode) popoverHexCode.textContent = sampleColor;
                if (popoverHexInput) popoverHexInput.value = sampleColor;
                if (btnPopoverDeletePath) {
                    btnPopoverDeletePath.innerHTML = `<i class="fa-solid fa-trash-can"></i> Xóa ${matched.length} Nét (Del)`;
                }

                if (svgDirectColorPopover && vectorResultWrapper) {
                    const wrapperRect = vectorResultWrapper.getBoundingClientRect();
                    let popX = selRight - wrapperRect.left + 12;
                    let popY = selTop - wrapperRect.top;

                    const popWidth = 270;
                    const popHeight = 240;
                    if (popX + popWidth > wrapperRect.width) {
                        popX = Math.max(10, selLeft - wrapperRect.left - popWidth - 12);
                    }
                    if (popY + popHeight > wrapperRect.height) {
                        popY = Math.max(10, wrapperRect.height - popHeight - 15);
                    }
                    if (popY < 10) popY = 10;

                    svgDirectColorPopover.style.left = `${popX}px`;
                    svgDirectColorPopover.style.top = `${popY}px`;
                    svgDirectColorPopover.classList.remove('hidden');
                }
            });
        }

        initBoxSelectOnStage(vectorComparisonStage, () => vectorSvgContainer);
        initBoxSelectOnStage(vectorSingleStage, () => vectorSingleSvgContainer);

        if (btnToggleEraserMode) {
            btnToggleEraserMode.addEventListener('click', () => {
                isEraserMode = !isEraserMode;
                if (isEraserMode) {
                    if (isBoxSelectMode) setBoxSelectMode(false);
                    btnToggleEraserMode.classList.add('btn-eraser-active');
                    if (eraserBtnText) eraserBtnText.textContent = 'Đang Bật Tẩy (Click xóa)';
                    if (vectorComparisonStage) vectorComparisonStage.classList.add('eraser-mode-active');
                    if (vectorSingleStage) vectorSingleStage.classList.add('eraser-mode-active');
                    hideDirectColorPopover();
                    showToast('🧹 Chế độ Bút Tẩy ĐANG BẬT: Click chuột vào bất kỳ nét vẽ nào để xóa ngay!', 'warning');
                } else {
                    btnToggleEraserMode.classList.remove('btn-eraser-active');
                    if (eraserBtnText) eraserBtnText.textContent = 'Bút Tẩy Nét';
                    if (vectorComparisonStage) vectorComparisonStage.classList.remove('eraser-mode-active');
                    if (vectorSingleStage) vectorSingleStage.classList.remove('eraser-mode-active');
                    showToast('Đã tắt Bút Tẩy. Trở về chế độ chọn & đổi màu nét.', 'info');
                }
            });
        }

        // Global Keydown Listener for Delete / Backspace and Ctrl+Z
        window.addEventListener('keydown', (e) => {
            // Delete / Backspace
            if ((activeBoxSelectedPaths.length > 0 || activeSelectedPath) && (e.key === 'Delete' || e.key === 'Backspace')) {
                const tag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
                if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

                e.preventDefault();
                if (activeBoxSelectedPaths.length > 0) {
                    deleteBoxSelectedElements();
                } else {
                    deleteTargetElement(activeSelectedPath);
                }
            }

            // Ctrl+Z Undo
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
                const tag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
                if (tag === 'input' || tag === 'textarea') return;

                if (paintBucketUndoStack.length > 0) {
                    e.preventDefault();
                    if (btnUndoPaintBucket) btnUndoPaintBucket.click();
                }
            }
        });

        // Undo Action
        if (btnUndoPaintBucket) {
            btnUndoPaintBucket.addEventListener('click', () => {
                if (paintBucketUndoStack.length === 0) return;
                const prev = paintBucketUndoStack.pop();
                if (prev) {
                    currentVectorSvgContent = prev;
                    if (lastVectorResult) lastVectorResult.svg_content = prev;
                    if (vectorSvgContainer) vectorSvgContainer.innerHTML = prev;
                    if (vectorSingleSvgContainer) vectorSingleSvgContainer.innerHTML = prev;
                    if (btnDownloadVectorSvg) {
                        const blob = new Blob([prev], { type: 'image/svg+xml;charset=utf-8' });
                        btnDownloadVectorSvg.href = URL.createObjectURL(blob);
                    }
                    if (lastVectorResult && lastVectorResult.stats) {
                        const tempDiv = document.createElement('div');
                        tempDiv.innerHTML = prev;
                        const pCount = tempDiv.querySelectorAll('path').length;
                        lastVectorResult.stats.path_count = pCount;
                        if (resPathCount) resPathCount.textContent = pCount.toLocaleString();
                    }
                    renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                    hideDirectColorPopover();
                    showToast('Đã hoàn tác thao tác vừa rồi!', 'info');
                }
                if (paintBucketUndoStack.length === 0) {
                    btnUndoPaintBucket.classList.add('hidden');
                }
            });
        }

        // Attach Direct On-Image click handler to SVG containers
        function attachDirectOnImageClickHandler(container) {
            if (!container || container._hasDirectOnImageHandler) return;
            container._hasDirectOnImageHandler = true;

            container.addEventListener('click', (e) => {
                if (isBoxSelectMode || justFinishedBoxSelect) return;
                const target = e.target.closest('path') || e.target.closest('circle') || e.target.closest('polygon') || e.target.closest('rect');
                if (!target) return;

                e.preventDefault();
                e.stopPropagation();

                // If Eraser Mode is active, delete path immediately!
                if (isEraserMode) {
                    deleteTargetElement(target);
                    return;
                }

                // Remove highlight from previous
                if (activeSelectedPath) {
                    activeSelectedPath.classList.remove('vector-path-active-target');
                }
                activeSelectedPath = target;
                target.classList.add('vector-path-active-target');

                // Determine whether target is stroke-oriented or fill-oriented
                const rawFill = (target.getAttribute('fill') || target.style.fill || '').trim();
                const rawStroke = (target.getAttribute('stroke') || target.style.stroke || '').trim();
                const isNoneFill = !rawFill || rawFill === 'none' || rawFill === 'transparent';
                const hasStroke = rawStroke && rawStroke !== 'none' && rawStroke !== 'transparent';
                const isLine = target.tagName.toLowerCase() === 'line' || target.tagName.toLowerCase() === 'polyline';

                let detectedMode = 'stroke';
                let curColor = '#FACC15';

                if (isNoneFill || isLine) {
                    // Pure stroke path (Line Art / Sketch / CAD outline) -> Default to stroke mode!
                    detectedMode = 'stroke';
                    curColor = rawStroke || '#FACC15';
                } else if (rawFill && !hasStroke) {
                    // Solid fill shape without stroke -> Default to fill mode!
                    detectedMode = 'fill';
                    curColor = rawFill;
                } else if (rawFill && hasStroke) {
                    if (rawFill.toUpperCase() === rawStroke.toUpperCase()) {
                        detectedMode = 'both';
                        curColor = rawFill;
                    } else {
                        detectedMode = 'stroke';
                        curColor = rawStroke;
                    }
                } else {
                    detectedMode = 'stroke';
                    curColor = rawStroke || rawFill || '#FACC15';
                }

                setPopoverTargetMode(detectedMode);

                const normColor = normalizeAnyColorToHex(curColor) || (curColor.startsWith('#') && curColor.length === 7 ? curColor : '#FACC15');
                curColor = normColor.toUpperCase();

                // Region name
                const partName = target.getAttribute('data-part') || (detectedMode === 'stroke' ? 'Nét viền' : 'Chi tiết vector');

                if (popoverRegionTitle) {
                    popoverRegionTitle.innerHTML = `<i class="fa-solid fa-paintbrush text-cyan"></i> Đổi màu: <strong>${partName}</strong>`;
                }
                if (popoverPartBadge) {
                    popoverPartBadge.textContent = detectedMode === 'stroke' ? 'Nét vẽ' : (detectedMode === 'fill' ? 'Màu ruột' : 'Nét & Ruột');
                }
                if (popoverNativeColor) {
                    popoverNativeColor.value = curColor;
                }
                if (popoverHexCode) {
                    popoverHexCode.textContent = curColor;
                }
                if (popoverHexInput) {
                    popoverHexInput.value = curColor;
                }

                // Position popover near mouse click inside vectorResultWrapper
                if (svgDirectColorPopover && vectorResultWrapper) {
                    const wrapperRect = vectorResultWrapper.getBoundingClientRect();
                    let popX = e.clientX - wrapperRect.left + 15;
                    let popY = e.clientY - wrapperRect.top + 15;

                    const popWidth = 270;
                    const popHeight = 225;
                    if (popX + popWidth > wrapperRect.width) {
                        popX = Math.max(10, wrapperRect.width - popWidth - 15);
                    }
                    if (popY + popHeight > wrapperRect.height) {
                        popY = Math.max(10, wrapperRect.height - popHeight - 15);
                    }

                    svgDirectColorPopover.style.left = `${popX}px`;
                    svgDirectColorPopover.style.top = `${popY}px`;
                    svgDirectColorPopover.classList.remove('hidden');
                }
            });
        }

        // Close popover when clicking outside
        document.addEventListener('click', (e) => {
            if (justFinishedBoxSelect) return;
            if (svgDirectColorPopover && !svgDirectColorPopover.classList.contains('hidden')) {
                if (!svgDirectColorPopover.contains(e.target) && !e.target.closest('path, circle, polygon, rect, line, polyline')) {
                    hideDirectColorPopover();
                }
            }
        });
        // AI Auto-Colorize for Line Art / Character
        if (btnApplyAutoColorize && selAutoColorizeTheme) {
            btnApplyAutoColorize.addEventListener('click', async () => {
                if (!lastVectorResult) {
                    showToast('Chưa có ảnh vector để tô màu!', 'warning');
                    return;
                }
                const theme = selAutoColorizeTheme.value;
                showToast('AI đang phân tích các vùng mắt, mặt, áo, thắt lưng để tự động phối màu...', 'info');

                try {
                    const fd = new FormData();
                    fd.append('theme', theme);
                    fd.append('filename', lastVectorResult.filename || '');
                    fd.append('input_filename', lastVectorResult.input_filename || '');
                    fd.append('svg_xml', currentVectorSvgContent || lastVectorResult.svg_content || '');

                    const resp = await fetch('/api/svg/auto-colorize', {
                        method: 'POST',
                        body: fd
                    });
                    const res = await resp.json();

                    if (res.status === 'success' && res.data && res.data.colorized_svg) {
                        if (currentVectorSvgContent) {
                            paintBucketUndoStack.push(currentVectorSvgContent);
                            if (btnUndoPaintBucket) btnUndoPaintBucket.classList.remove('hidden');
                        }

                        currentVectorSvgContent = res.data.colorized_svg;
                        if (lastVectorResult) lastVectorResult.svg_content = currentVectorSvgContent;

                        if (vectorSvgContainer) vectorSvgContainer.innerHTML = currentVectorSvgContent;
                        if (vectorSingleSvgContainer) vectorSingleSvgContainer.innerHTML = currentVectorSvgContent;

                        if (btnDownloadVectorSvg) {
                            const blob = new Blob([currentVectorSvgContent], { type: 'image/svg+xml;charset=utf-8' });
                            btnDownloadVectorSvg.href = URL.createObjectURL(blob);
                        }

                        renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                        showToast(`AI đã tự động đổ màu ${res.data.region_count} chi tiết (mắt, mặt, áo, thắt lưng)!`, 'success');
                    } else {
                        showToast(res.message || 'Lỗi khi AI phối màu chi tiết', 'error');
                    }
                } catch (e) {
                    showToast('Lỗi kết nối: ' + e.message, 'error');
                }
            });
        }

        // Toggle Recolor Tools Panel
        if (btnToggleRecolorPanel && vectorRecolorToolsPanel) {
            btnToggleRecolorPanel.addEventListener('click', () => {
                const isHidden = vectorRecolorToolsPanel.classList.toggle('hidden');
                if (lblToggleRecolor) {
                    lblToggleRecolor.textContent = isHidden ? 'Tùy Chọn Đổi Tông Màu AI' : 'Đóng Bộ Tùy Chọn';
                }
            });
        }

        // Tint Chips listener
        if (tintChips) {
            tintChips.forEach(chip => {
                chip.addEventListener('click', () => {
                    const c = chip.getAttribute('data-color');
                    if (pickerSingleTint && c) {
                        pickerSingleTint.value = c;
                    }
                    if (txtCustomTintHex && c) {
                        txtCustomTintHex.value = c;
                    }
                });
            });
        }

        const txtCustomTintHex = document.getElementById('txtCustomTintHex');
        const btnPasteCustomTint = document.getElementById('btnPasteCustomTint');

        if (btnPasteCustomTint && txtCustomTintHex) {
            btnPasteCustomTint.addEventListener('click', async () => {
                try {
                    const text = await navigator.clipboard.readText();
                    if (text) {
                        txtCustomTintHex.value = text.trim();
                        const normalized = normalizeAnyColorToHex(text);
                        if (normalized && pickerSingleTint) {
                            pickerSingleTint.value = normalized;
                        }
                        showToast(`Đã nhận mã màu: ${text.trim()}`, 'info');
                    }
                } catch (e) {
                    txtCustomTintHex.focus();
                    showToast('Vui lòng dán mã màu trực tiếp vào ô!', 'info');
                }
            });
        }

        if (txtCustomTintHex && pickerSingleTint) {
            txtCustomTintHex.addEventListener('input', () => {
                const normalized = normalizeAnyColorToHex(txtCustomTintHex.value);
                if (normalized) {
                    pickerSingleTint.value = normalized;
                }
            });
        }

        // Apply Single Tint & Bust All Dark Lines / Stray Fringes
        if (btnApplySingleTint && pickerSingleTint) {
            btnApplySingleTint.addEventListener('click', () => {
                if (!originalVectorSvgContent || !lastVectorResult) {
                    showToast('Chưa có ảnh vector để đổi màu!', 'warning');
                    return;
                }
                let targetColor = pickerSingleTint.value.toUpperCase();
                if (txtCustomTintHex && txtCustomTintHex.value.trim()) {
                    const customNorm = normalizeAnyColorToHex(txtCustomTintHex.value.trim());
                    if (customNorm) {
                        targetColor = customNorm;
                        pickerSingleTint.value = customNorm;
                    }
                }
                const allColors = getAllSvgHexColors(originalVectorSvgContent);

                if (allColors.length === 0) {
                    showToast('Không tìm thấy màu sắc trong file SVG để đổi nét!', 'warning');
                    return;
                }

                let darkCount = 0;
                allColors.forEach(c => {
                    if (getHexLuminance(c) < 115) {
                        activeColorReplacements[c] = targetColor;
                        darkCount++;
                    }
                });

                // Fallback: If no dark lines detected (e.g. pastel drawing), map all colors
                if (darkCount === 0) {
                    allColors.forEach(c => {
                        activeColorReplacements[c] = targetColor;
                    });
                    darkCount = allColors.length;
                }

                applyVectorColorReplacements();
                renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                showToast(`Đã đổi sạch toàn bộ nét vẽ (${darkCount} sắc thái) sang màu ${targetColor}! Không còn nét đen sót lại.`, 'success');
            });
        }

        // Apply AI Presets Palette with Dark Line Clustering
        if (btnApplyVectorPalette && selVectorRecolorPalette) {
            btnApplyVectorPalette.addEventListener('click', () => {
                if (!originalVectorSvgContent || !lastVectorResult) {
                    showToast('Chưa có ảnh vector để đổi màu!', 'warning');
                    return;
                }
                const pKey = selVectorRecolorPalette.value;
                const palMap = {
                    cyberpunk: ['#00F2FE', '#4FACFE', '#FF007F', '#7928CA', '#06B6D4', '#9B51E0', '#FF5500'],
                    sunset: ['#FFAA00', '#FF5500', '#FF0055', '#990033', '#FFD200', '#FF8F00', '#EA580C'],
                    pastel: ['#FFB3BA', '#FFDFBA', '#FFFFBA', '#BAFFC9', '#BAE1FF', '#E8C5FF', '#FBCFE8'],
                    emerald: ['#10B981', '#059669', '#047857', '#065F46', '#34D399', '#6EE7B7', '#A7F3D0'],
                    monochrome: ['#FFFFFF', '#E2E8F0', '#94A3B8', '#475569', '#1E293B', '#0F172A', '#000000'],
                    luxury_gold: ['#FFD700', '#D4AF37', '#AA771C', '#85581A', '#FBBF24', '#F59E0B', '#B45309'],
                    synthwave: ['#FF007F', '#7928CA', '#00F2FE', '#FFE600', '#FF5E36', '#3B82F6', '#8B5CF6']
                };
                const targetPalette = palMap[pKey] || palMap.cyberpunk;
                const allColors = getAllSvgHexColors(originalVectorSvgContent);

                const primaryDarkTarget = targetPalette[0];
                let nonDarkIdx = 1;

                allColors.forEach(c => {
                    if (getHexLuminance(c) < 115) {
                        activeColorReplacements[c] = primaryDarkTarget.toUpperCase();
                    } else {
                        const mapped = targetPalette[nonDarkIdx % targetPalette.length];
                        activeColorReplacements[c] = mapped.toUpperCase();
                        nonDarkIdx++;
                    }
                });

                applyVectorColorReplacements();
                renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                const pName = selVectorRecolorPalette.options[selVectorRecolorPalette.selectedIndex].text;
                showToast(`Đã áp dụng tông màu AI "${pName}" (khử sạch viền đen)!`, 'success');
            });
        }

        // Reset Original Colors
        if (btnResetVectorColors) {
            btnResetVectorColors.addEventListener('click', () => {
                if (!originalVectorSvgContent || !lastVectorResult) return;
                activeColorReplacements = {};
                applyVectorColorReplacements();
                renderVectorColorSwatches(lastVectorResult.stats && lastVectorResult.stats.palette);
                showToast('Đã khôi phục toàn bộ màu nét vẽ gốc ban đầu!', 'info');
            });
        }

        // Apply Replacements Live into SVG DOM with Fast Regex Lookahead
        function applyVectorColorReplacements() {
            if (!originalVectorSvgContent) return;

            let updatedSvg = originalVectorSvgContent;
            let editCount = 0;

            for (const [origHex, newHex] of Object.entries(activeColorReplacements)) {
                if (!origHex || !newHex || origHex.toUpperCase() === newHex.toUpperCase()) continue;
                editCount++;
                const esc = origHex.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                const re = new RegExp(esc + '(?![0-9a-fA-F])', 'gi');
                updatedSvg = updatedSvg.replace(re, newHex);
            }

            currentVectorSvgContent = updatedSvg;
            if (lastVectorResult) {
                lastVectorResult.svg_content = updatedSvg;
            }

            // Live update preview containers
            if (vectorSvgContainer) vectorSvgContainer.innerHTML = updatedSvg;
            if (vectorSingleSvgContainer) vectorSingleSvgContainer.innerHTML = updatedSvg;

            // Update download link
            if (btnDownloadVectorSvg) {
                const blob = new Blob([updatedSvg], { type: 'image/svg+xml;charset=utf-8' });
                const blobUrl = URL.createObjectURL(blob);
                btnDownloadVectorSvg.href = blobUrl;
                btnDownloadVectorSvg.setAttribute('download', (lastVectorResult && lastVectorResult.clean_filename) || 'custom_vector.svg');
            }

            // Status and Reset button
            if (btnResetVectorColors) {
                if (editCount > 0) {
                    btnResetVectorColors.classList.remove('hidden');
                } else {
                    btnResetVectorColors.classList.add('hidden');
                }
            }
            if (vectorColorEditStatus) {
                if (editCount > 0) {
                    vectorColorEditStatus.textContent = `Đã đổi ${editCount} màu sắc nét vẽ (Khử sạch viền đen)`;
                } else {
                    vectorColorEditStatus.textContent = 'Bấm trực tiếp vào từng ô màu để đổi màu nét vẽ';
                }
            }
        }

        // Render Interactive Color Swatches with Grouping & Smart Tolerance
        function renderVectorColorSwatches(palette) {
            if (!vectorResultPalette) return;
            vectorResultPalette.innerHTML = '';

            const allColors = getAllSvgHexColors(originalVectorSvgContent);
            if (allColors.length === 0) {
                vectorResultPalette.innerHTML = '<span style="color: var(--text-muted); font-size: 12px;">Không tìm thấy mã màu rõ ràng trong file SVG.</span>';
                return;
            }

            // Count occurrences in original SVG
            const colorCounts = {};
            const matches = originalVectorSvgContent.match(/#[0-9a-fA-F]{6}\b/g) || [];
            matches.forEach(c => {
                const u = c.toUpperCase();
                colorCounts[u] = (colorCounts[u] || 0) + 1;
            });

            // Group dark line shades (lum < 100) together into one primary swatch
            const darkShades = [];
            const otherColors = [];

            allColors.forEach(c => {
                if (getHexLuminance(c) < 100) {
                    darkShades.push(c);
                } else {
                    otherColors.push(c);
                }
            });

            // Sort dark shades by frequency
            darkShades.sort((a, b) => (colorCounts[b] || 0) - (colorCounts[a] || 0));
            // Sort other colors by frequency
            otherColors.sort((a, b) => (colorCounts[b] || 0) - (colorCounts[a] || 0));

            // List of display cards
            const displayGroups = [];

            if (darkShades.length > 0) {
                displayGroups.push({
                    type: 'dark_group',
                    primaryHex: darkShades[0],
                    members: darkShades,
                    label: `Nét vẽ & viền đen (${darkShades.length} sắc thái)`
                });
            }

            otherColors.slice(0, 20).forEach(c => {
                displayGroups.push({
                    type: 'single',
                    primaryHex: c,
                    members: [c],
                    label: c
                });
            });

            displayGroups.forEach(group => {
                const origHex = group.primaryHex.toUpperCase();
                const currentHex = (activeColorReplacements[origHex] || origHex).toUpperCase();
                const isEdited = Boolean(activeColorReplacements[origHex] && activeColorReplacements[origHex] !== origHex);

                const card = document.createElement('div');
                card.className = `swatch-pill interactive-swatch ${isEdited ? 'is-customized' : ''}`;
                const titleText = group.type === 'dark_group'
                    ? `Màu nét chính: ${origHex} - Nhóm ${group.members.length} sắc thái viền đen. Bấm để đổi toàn bộ nét vẽ mà không lo sót viền đen!`
                    : `Màu: ${origHex} - Bấm để chọn màu thay thế`;
                card.title = titleText;

                const badgeHtml = group.type === 'dark_group' && group.members.length > 1
                    ? `<span class="swatch-group-badge" title="${group.members.length} sắc độ viền đen được đồng bộ">${group.members.length} nét viền</span>`
                    : '';

                card.innerHTML = `
                    <input type="color" class="swatch-native-picker" value="${currentHex}">
                    <span class="swatch-color-dot" style="background-color: ${currentHex}"></span>
                    <span class="swatch-hex-text">${currentHex}</span>
                    ${badgeHtml}
                    <i class="fa-solid fa-pen-to-square" style="font-size: 10px; opacity: ${isEdited ? '1' : '0.4'}; color: ${isEdited ? '#06b6d4' : 'inherit'}; margin-left: 3px;"></i>
                `;

                const picker = card.querySelector('.swatch-native-picker');
                const dot = card.querySelector('.swatch-color-dot');
                const text = card.querySelector('.swatch-hex-text');
                const icon = card.querySelector('i');

                const onColorChange = (newVal) => {
                    const newHex = newVal.toUpperCase();
                    dot.style.backgroundColor = newHex;
                    text.textContent = newHex;
                    card.classList.add('is-customized');
                    if (icon) {
                        icon.style.opacity = '1';
                        icon.style.color = '#06b6d4';
                    }

                    const useSmartTolerance = !chkSmartColorTolerance || chkSmartColorTolerance.checked;

                    if (group.type === 'dark_group' || (useSmartTolerance && getHexLuminance(origHex) < 110)) {
                        // Recolor all dark line shades in this group and across the SVG
                        const allDark = group.type === 'dark_group' ? group.members : allColors.filter(c => getHexLuminance(c) < 115);
                        allDark.forEach(member => {
                            activeColorReplacements[member] = newHex;
                        });
                        activeColorReplacements[origHex] = newHex;
                    } else if (useSmartTolerance) {
                        // For other colors, replace near shades with small color distance
                        allColors.forEach(c => {
                            if (getColorDistance(c, origHex) < 45) {
                                activeColorReplacements[c] = newHex;
                            }
                        });
                        activeColorReplacements[origHex] = newHex;
                    } else {
                        // Strict 1-to-1 replacement
                        activeColorReplacements[origHex] = newHex;
                    }

                    applyVectorColorReplacements();
                };

                picker.addEventListener('input', (e) => onColorChange(e.target.value));
                picker.addEventListener('change', (e) => onColorChange(e.target.value));

                vectorResultPalette.appendChild(card);
            });
        }
        // Display Vector Result (Single)
        function displayVectorResult(data) {
            if (!data) return;

            if (vectorBatchResultsContainer) vectorBatchResultsContainer.classList.add('hidden');
            if (vectorResultWrapper) vectorResultWrapper.classList.remove('hidden');
            if (vectorStatusBadge) {
                vectorStatusBadge.className = 'preview-badge badge-success';
                vectorStatusBadge.textContent = 'Hoàn thành 100% Vector';
            }

            attachDirectOnImageClickHandler(vectorSvgContainer);
            attachDirectOnImageClickHandler(vectorSingleSvgContainer);
            // Store original and current SVG contents (with guaranteed responsive viewBox)
            const normalizedSvg = ensureSvgViewBox(data.svg_content);
            data.svg_content = normalizedSvg;
            originalVectorSvgContent = normalizedSvg;
            currentVectorSvgContent = normalizedSvg;
            activeColorReplacements = {};

            if (vectorSvgOverlay) {
                vectorSvgOverlay.style.clipPath = 'inset(0 0 0 50%)';
                vectorSvgOverlay.style.webkitClipPath = 'inset(0 0 0 50%)';
            }
            if (vectorSliderDivider) {
                vectorSliderDivider.style.left = '50%';
            }

            if (btnResetVectorColors) btnResetVectorColors.classList.add('hidden');
            if (vectorColorEditStatus) vectorColorEditStatus.textContent = 'Bấm trực tiếp vào từng ô màu để đổi màu nét vẽ';

            // Set images
            if (vectorImgOriginal) vectorImgOriginal.src = data.original_url;
            if (vectorSvgContainer) vectorSvgContainer.innerHTML = normalizedSvg;
            if (vectorSingleSvgContainer) vectorSingleSvgContainer.innerHTML = normalizedSvg;

            // Set quality metrics
            if (resPathCount) resPathCount.textContent = (data.stats.path_count || 0).toLocaleString();
            if (resColorCount) resColorCount.textContent = (data.stats.colors_count || 0).toLocaleString();
            if (resSvgSize) resSvgSize.textContent = `${data.stats.svg_size_kb} KB`;
            if (resDuration) resDuration.textContent = `${data.stats.duration_sec}s`;

            // Interactive Palette swatches
            renderVectorColorSwatches(data.stats.palette || []);

            // Setup download link
            if (btnDownloadVectorSvg) {
                const blob = new Blob([data.svg_content], { type: 'image/svg+xml;charset=utf-8' });
                const blobUrl = URL.createObjectURL(blob);
                btnDownloadVectorSvg.href = blobUrl;
                btnDownloadVectorSvg.setAttribute('download', data.clean_filename);
            }

            // Init slider divider
            initComparisonSlider();
        }

        // Direct Import of .SVG files into Studio without raster vectorization
        const btnDirectImportBatchSvg = document.getElementById('btnDirectImportBatchSvg');
        const batchSvgDirectFileInput = document.getElementById('batchSvgDirectFileInput');

        async function processImportedSvgFiles(files) {
            if (!files || files.length === 0) return;
            const svgFiles = Array.from(files).filter(f => f.name.toLowerCase().endsWith('.svg') || f.type === 'image/svg+xml');
            if (svgFiles.length === 0) {
                showToast('Không tìm thấy tệp .SVG hợp lệ!', 'warning');
                return;
            }

            showToast(`Đang nạp ${svgFiles.length} tệp SVG vào xưởng...`, 'info');
            const loadedItems = [];

            for (let i = 0; i < svgFiles.length; i++) {
                const file = svgFiles[i];
                try {
                    const svgText = await new Promise((resolve, reject) => {
                        const reader = new FileReader();
                        reader.onload = (e) => resolve(e.target.result);
                        reader.onerror = reject;
                        reader.readAsText(file);
                    });

                    const hexColors = getAllSvgHexColors(svgText);
                    const pathMatches = svgText.match(/<(path|circle|rect|polygon|polyline|ellipse|line)\b/gi) || [];

                    loadedItems.push({
                        clean_filename: file.name,
                        download_url: URL.createObjectURL(file),
                        svg_content: svgText,
                        original_svg: svgText,
                        stats: {
                            path_count: pathMatches.length || 1,
                            colors_count: hexColors.length,
                            svg_size_kb: (file.size / 1024).toFixed(1),
                            duration_sec: 0,
                            palette: hexColors
                        }
                    });
                } catch (err) {
                    console.error('Error reading svg file:', file.name, err);
                }
            }

            if (loadedItems.length === 0) {
                showToast('Không thể đọc nội dung tệp SVG!', 'error');
                return;
            }

            if (loadedItems.length === 1) {
                lastVectorResult = loadedItems[0];
                if (btnBackToBatchResults) btnBackToBatchResults.classList.add('hidden');
                displayVectorResult(loadedItems[0]);
                showToast(`Đã mở tệp ${loadedItems[0].clean_filename} thành công!`, 'success');
            } else {
                lastVectorBatchResults = {
                    count: loadedItems.length,
                    results: loadedItems,
                    zip_url: '#',
                    zip_filename: `Batch_${loadedItems.length}_SVGs.zip`
                };
                displayBatchVectorResults(lastVectorBatchResults);
                showToast(`Đã nạp thành công ${loadedItems.length} tệp SVG vào Xưởng Chỉnh Sửa Hàng Loạt!`, 'success');
            }
        }

        if (btnDirectImportBatchSvg && batchSvgDirectFileInput) {
            btnDirectImportBatchSvg.addEventListener('click', () => {
                batchSvgDirectFileInput.click();
            });
            batchSvgDirectFileInput.addEventListener('change', (e) => {
                if (e.target.files && e.target.files.length > 0) {
                    processImportedSvgFiles(e.target.files);
                }
                batchSvgDirectFileInput.value = '';
            });
        }

        // Multi-SVG Batch Studio State & Controls
        let selectedBatchIndices = new Set();
        let batchSvgUndoStack = [];

        const batchEditingTargetCountBadge = document.getElementById('batchEditingTargetCountBadge');
        const chkBatchSelectAllFiles = document.getElementById('chkBatchSelectAllFiles');
        const btnBatchUndoAll = document.getElementById('btnBatchUndoAll');

        // Tool A controls
        const batchStrokeHexInput = document.getElementById('batchStrokeHexInput');
        const btnBatchPasteStrokeHex = document.getElementById('btnBatchPasteStrokeHex');
        const batchStrokeColorPicker = document.getElementById('batchStrokeColorPicker');
        const chkBatchSmartTolerance = document.getElementById('chkBatchSmartTolerance');
        const btnBatchApplyStrokeRecolor = document.getElementById('btnBatchApplyStrokeRecolor');

        // Tool B controls
        const batchFindColorInput = document.getElementById('batchFindColorInput');
        const batchFindColorPicker = document.getElementById('batchFindColorPicker');
        const batchReplaceColorInput = document.getElementById('batchReplaceColorInput');
        const batchReplaceColorPicker = document.getElementById('batchReplaceColorPicker');
        const btnBatchPasteReplaceColor = document.getElementById('btnBatchPasteReplaceColor');
        const btnBatchApplyFindReplace = document.getElementById('btnBatchApplyFindReplace');

        // Tool C controls
        const selBatchAiPalette = document.getElementById('selBatchAiPalette');
        const btnBatchApplyAiPalette = document.getElementById('btnBatchApplyAiPalette');

        function updateBatchSelectedBadge() {
            if (batchEditingTargetCountBadge && lastVectorBatchResults) {
                const total = lastVectorBatchResults.results.length;
                const selCount = selectedBatchIndices.size;
                batchEditingTargetCountBadge.textContent = `Đang chọn ${selCount}/${total} file`;
                if (selCount === 0) {
                    batchEditingTargetCountBadge.style.color = '#94a3b8';
                } else {
                    batchEditingTargetCountBadge.style.color = '#38bdf8';
                }
            }
        }

        function updateBatchCardDom(idx, item) {
            if (!vectorBatchResultsGrid) return;
            const cards = vectorBatchResultsGrid.querySelectorAll('.batch-svg-card');
            const card = cards[idx];
            if (!card) return;
            const previewBox = card.querySelector('.batch-svg-preview-box');
            if (previewBox) {
                previewBox.innerHTML = item.svg_content;
            }
            const dlBtn = card.querySelector('.btn-card-dl');
            if (dlBtn) {
                const blob = new Blob([item.svg_content], { type: 'image/svg+xml;charset=utf-8' });
                dlBtn.href = URL.createObjectURL(blob);
            }
        }

        function pushBatchUndo() {
            if (!lastVectorBatchResults || !lastVectorBatchResults.results) return;
            const snapshot = lastVectorBatchResults.results.map(r => ({
                clean_filename: r.clean_filename,
                svg_content: r.svg_content
            }));
            batchSvgUndoStack.push(snapshot);
            if (btnBatchUndoAll) btnBatchUndoAll.classList.remove('hidden');
        }

        // Display Batch Vector Results (Multi-File Grid)
        function displayBatchVectorResults(batchData) {
            if (!batchData || !batchData.results) return;

            if (vectorResultWrapper) vectorResultWrapper.classList.add('hidden');
            if (vectorBatchResultsContainer) vectorBatchResultsContainer.classList.remove('hidden');

            if (vectorStatusBadge) {
                vectorStatusBadge.className = 'preview-badge badge-success';
                vectorStatusBadge.textContent = `Hoàn thành (${batchData.count} ảnh SVG)`;
            }

            if (vectorBatchSuccessCount) {
                vectorBatchSuccessCount.textContent = batchData.count;
            }

            if (btnDownloadVectorBatchZip) {
                btnDownloadVectorBatchZip.href = batchData.zip_url || '#';
                btnDownloadVectorBatchZip.setAttribute('download', batchData.zip_filename || 'Batch_SVG_Vector.zip');
            }

            // Initialize all items as selected for batch editing
            selectedBatchIndices = new Set(batchData.results.map((_, i) => i));
            if (chkBatchSelectAllFiles) chkBatchSelectAllFiles.checked = true;
            updateBatchSelectedBadge();

            if (vectorBatchResultsGrid) {
                vectorBatchResultsGrid.innerHTML = '';

                batchData.results.forEach((item, idx) => {
                    const card = document.createElement('div');
                    card.className = 'batch-svg-card';

                    const paths = item.stats.path_count || 0;
                    const colors = item.stats.colors_count || 0;
                    const sizeKb = item.stats.svg_size_kb || 0;
                    const dur = item.stats.duration_sec || 0;

                    card.setAttribute('data-idx', idx);
                    const isSelected = selectedBatchIndices.has(idx);
                    if (isSelected) {
                        card.classList.add('is-selected');
                    } else {
                        card.classList.add('is-deselected');
                    }

                    card.innerHTML = `
                        <div class="batch-card-checkbox-wrapper" title="Chọn file này để chỉnh sửa đồng thời">
                            <input type="checkbox" class="batch-card-checkbox" data-idx="${idx}" ${isSelected ? 'checked' : ''}>
                            <span class="batch-card-checkbox-label">Chọn</span>
                        </div>
                        <div class="batch-svg-preview-box bg-checkerboard">
                            ${item.svg_content}
                        </div>
                        <div class="batch-svg-info">
                            <div class="batch-svg-name" title="${item.clean_filename}">${item.clean_filename}</div>
                            <div class="batch-svg-badges">
                                <span class="batch-svg-badge text-cyan" title="Số lượng đường cong Bézier"><i class="fa-solid fa-bezier-curve"></i> ${paths.toLocaleString()} nét</span>
                                <span class="batch-svg-badge text-emerald" title="Số lượng màu sắc"><i class="fa-solid fa-palette"></i> ${colors} màu</span>
                                <span class="batch-svg-badge text-violet" title="Dung lượng file SVG">${sizeKb} KB</span>
                                <span class="batch-svg-badge text-amber" title="Thời gian xử lý">${dur}s</span>
                            </div>
                            <div class="batch-svg-actions">
                                <a href="${item.download_url}" download="${item.clean_filename}" class="btn-card-action btn-card-dl" title="Tải xuống file .SVG này">
                                    <i class="fa-solid fa-download"></i> Tải SVG
                                </a>
                                <button type="button" class="btn-card-action btn-card-recolor" data-idx="${idx}" title="Chỉnh màu các nét vẽ của ảnh này">
                                    <i class="fa-solid fa-palette"></i> Chỉnh Màu
                                </button>
                                <button type="button" class="btn-card-action btn-card-inspect" data-idx="${idx}" title="Mở trong Trình Biên Soạn XML">
                                    <i class="fa-solid fa-code"></i> Soạn XML
                                </button>
                                <button type="button" class="btn-card-action btn-card-compare" data-idx="${idx}" title="Xem so sánh trước / sau với ảnh gốc">
                                    <i class="fa-solid fa-arrows-split-up-and-left"></i> So Sánh
                                </button>
                            </div>
                        </div>
                    `;

                    // Recolor button
                    const btnRecolor = card.querySelector('.btn-card-recolor');
                    if (btnRecolor) {
                        btnRecolor.addEventListener('click', () => {
                            lastVectorResult = item;
                            displayVectorResult(item);
                            if (btnBackToBatchResults) btnBackToBatchResults.classList.remove('hidden');
                            const recolorSection = document.querySelector('.palette-extract-row');
                            if (recolorSection) recolorSection.scrollIntoView({ behavior: 'smooth' });
                            showToast(`Đang mở bộ chỉnh màu nét vẽ cho ${item.clean_filename}`, 'info');
                        });
                    }

                    // Inspect XML button
                    const btnInspect = card.querySelector('.btn-card-inspect');
                    if (btnInspect) {
                        btnInspect.addEventListener('click', () => {
                            switchSvgSubMode('xml');
                            renderLiveSvg(item.svg_content, true);
                            showToast(`Đã mở ${item.clean_filename} trong Bộ Soạn Thảo XML!`, 'success');
                        });
                    }

                    // Compare slider button
                    const btnCompare = card.querySelector('.btn-card-compare');
                    if (btnCompare) {
                        btnCompare.addEventListener('click', () => {
                            lastVectorResult = item;
                            displayVectorResult(item);
                            if (btnBackToBatchResults) btnBackToBatchResults.classList.remove('hidden');
                            const previewCard = document.querySelector('.preview-card');
                            if (previewCard) previewCard.scrollIntoView({ behavior: 'smooth' });
                            showToast(`Đang hiển thị so sánh ảnh gốc & SVG của ${item.clean_filename}`, 'info');
                        });
                    }

                    // Checkbox listener
                    const cb = card.querySelector('.batch-card-checkbox');
                    if (cb) {
                        cb.addEventListener('change', (e) => {
                            if (e.target.checked) {
                                selectedBatchIndices.add(idx);
                                card.classList.remove('is-deselected');
                                card.classList.add('is-selected');
                            } else {
                                selectedBatchIndices.delete(idx);
                                card.classList.remove('is-selected');
                                card.classList.add('is-deselected');
                            }
                            if (chkBatchSelectAllFiles) {
                                chkBatchSelectAllFiles.checked = selectedBatchIndices.size === batchData.results.length;
                            }
                            updateBatchSelectedBadge();
                        });
                    }

                    vectorBatchResultsGrid.appendChild(card);
                });
            }
        }

        // Wire Batch Select All Checkbox
        if (chkBatchSelectAllFiles) {
            chkBatchSelectAllFiles.addEventListener('change', (e) => {
                const check = e.target.checked;
                if (!lastVectorBatchResults || !lastVectorBatchResults.results) return;
                selectedBatchIndices.clear();
                const cards = vectorBatchResultsGrid.querySelectorAll('.batch-svg-card');
                cards.forEach((cEl, i) => {
                    const cb = cEl.querySelector('.batch-card-checkbox');
                    if (cb) cb.checked = check;
                    if (check) {
                        selectedBatchIndices.add(i);
                        cEl.classList.remove('is-deselected');
                        cEl.classList.add('is-selected');
                    } else {
                        cEl.classList.remove('is-selected');
                        cEl.classList.add('is-deselected');
                    }
                });
                updateBatchSelectedBadge();
            });
        }

        // Wire Batch Undo
        if (btnBatchUndoAll) {
            btnBatchUndoAll.addEventListener('click', () => {
                if (batchSvgUndoStack.length === 0 || !lastVectorBatchResults) return;
                const prev = batchSvgUndoStack.pop();
                if (batchSvgUndoStack.length === 0) {
                    btnBatchUndoAll.classList.add('hidden');
                }
                prev.forEach((prevItem, idx) => {
                    if (lastVectorBatchResults.results[idx]) {
                        lastVectorBatchResults.results[idx].svg_content = prevItem.svg_content;
                        updateBatchCardDom(idx, lastVectorBatchResults.results[idx]);
                    }
                });
                showToast('Đã hoàn tác thao tác chỉnh sửa hàng loạt vừa rồi!', 'info');
            });
        }

        // Wire Tool A: Batch Stroke Recolor
        if (batchStrokeColorPicker && batchStrokeHexInput) {
            batchStrokeColorPicker.addEventListener('input', (e) => {
                batchStrokeHexInput.value = e.target.value.toUpperCase();
            });
            batchStrokeHexInput.addEventListener('input', () => {
                const norm = normalizeAnyColorToHex(batchStrokeHexInput.value);
                if (norm) batchStrokeColorPicker.value = norm;
            });
        }

        if (btnBatchPasteStrokeHex && batchStrokeHexInput) {
            btnBatchPasteStrokeHex.addEventListener('click', async () => {
                try {
                    const text = await navigator.clipboard.readText();
                    if (text) {
                        batchStrokeHexInput.value = text.trim();
                        const norm = normalizeAnyColorToHex(text);
                        if (norm && batchStrokeColorPicker) {
                            batchStrokeColorPicker.value = norm;
                        }
                        showToast(`Đã nhận mã màu: ${text.trim()}`, 'info');
                    }
                } catch (e) {
                    batchStrokeHexInput.focus();
                    showToast('Vui lòng dán mã màu trực tiếp vào ô!', 'info');
                }
            });
        }

        const batchChips = document.querySelectorAll('.btn-batch-chip');
        if (batchChips) {
            batchChips.forEach(chip => {
                chip.addEventListener('click', () => {
                    const c = chip.getAttribute('data-color');
                    if (c) {
                        if (batchStrokeColorPicker) batchStrokeColorPicker.value = c;
                        if (batchStrokeHexInput) batchStrokeHexInput.value = c;
                    }
                });
            });
        }

        if (btnBatchApplyStrokeRecolor) {
            btnBatchApplyStrokeRecolor.addEventListener('click', () => {
                if (!lastVectorBatchResults || !lastVectorBatchResults.results || selectedBatchIndices.size === 0) {
                    showToast('Vui lòng chọn ít nhất 1 file SVG để đổi màu nét!', 'warning');
                    return;
                }

                let targetColor = batchStrokeColorPicker ? batchStrokeColorPicker.value.toUpperCase() : '#FF0055';
                if (batchStrokeHexInput && batchStrokeHexInput.value.trim()) {
                    const customNorm = normalizeAnyColorToHex(batchStrokeHexInput.value.trim());
                    if (customNorm) {
                        targetColor = customNorm;
                    }
                }

                const useTolerance = chkBatchSmartTolerance ? chkBatchSmartTolerance.checked : true;
                pushBatchUndo();

                let modifiedFiles = 0;
                selectedBatchIndices.forEach(idx => {
                    const item = lastVectorBatchResults.results[idx];
                    if (!item || !item.svg_content) return;

                    let svg = item.svg_content;
                    const allHexes = getAllSvgHexColors(svg);
                    let hasDark = false;

                    allHexes.forEach(hex => {
                        const lum = getHexLuminance(hex);
                        if (!useTolerance || lum < 115) {
                            hasDark = true;
                            const esc = hex.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                            const re = new RegExp(esc + '(?![0-9a-fA-F])', 'gi');
                            svg = svg.replace(re, targetColor);
                        }
                    });

                    if (!hasDark && allHexes.length > 0) {
                        allHexes.forEach(hex => {
                            const esc = hex.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                            const re = new RegExp(esc + '(?![0-9a-fA-F])', 'gi');
                            svg = svg.replace(re, targetColor);
                        });
                    }

                    item.svg_content = svg;
                    updateBatchCardDom(idx, item);
                    modifiedFiles++;
                });

                showToast(`Đã đổi toàn bộ nét vẽ của ${modifiedFiles} file SVG sang màu ${targetColor}!`, 'success');
            });
        }

        // Wire Tool B: Batch Find & Replace
        if (batchFindColorPicker && batchFindColorInput) {
            batchFindColorPicker.addEventListener('input', (e) => {
                batchFindColorInput.value = e.target.value.toUpperCase();
            });
            batchFindColorInput.addEventListener('input', () => {
                const norm = normalizeAnyColorToHex(batchFindColorInput.value);
                if (norm) batchFindColorPicker.value = norm;
            });
        }

        if (batchReplaceColorPicker && batchReplaceColorInput) {
            batchReplaceColorPicker.addEventListener('input', (e) => {
                batchReplaceColorInput.value = e.target.value.toUpperCase();
            });
            batchReplaceColorInput.addEventListener('input', () => {
                const norm = normalizeAnyColorToHex(batchReplaceColorInput.value);
                if (norm) batchReplaceColorPicker.value = norm;
            });
        }

        if (btnBatchPasteReplaceColor && batchReplaceColorInput) {
            btnBatchPasteReplaceColor.addEventListener('click', async () => {
                try {
                    const text = await navigator.clipboard.readText();
                    if (text) {
                        batchReplaceColorInput.value = text.trim();
                        const norm = normalizeAnyColorToHex(text);
                        if (norm && batchReplaceColorPicker) {
                            batchReplaceColorPicker.value = norm;
                        }
                        showToast(`Đã nhận màu thay thế: ${text.trim()}`, 'info');
                    }
                } catch (e) {
                    batchReplaceColorInput.focus();
                    showToast('Vui lòng dán mã màu trực tiếp vào ô!', 'info');
                }
            });
        }

        if (btnBatchApplyFindReplace) {
            btnBatchApplyFindReplace.addEventListener('click', () => {
                if (!lastVectorBatchResults || !lastVectorBatchResults.results || selectedBatchIndices.size === 0) {
                    showToast('Vui lòng chọn ít nhất 1 file SVG!', 'warning');
                    return;
                }

                const rawFind = (batchFindColorInput && batchFindColorInput.value.trim()) || (batchFindColorPicker ? batchFindColorPicker.value : '');
                const rawReplace = (batchReplaceColorInput && batchReplaceColorInput.value.trim()) || (batchReplaceColorPicker ? batchReplaceColorPicker.value : '');

                const normFind = normalizeAnyColorToHex(rawFind);
                const normReplace = normalizeAnyColorToHex(rawReplace);

                if (!normFind || !normReplace) {
                    showToast('Vui lòng nhập mã màu cũ và mã màu mới hợp lệ!', 'warning');
                    return;
                }

                pushBatchUndo();

                let modifiedCount = 0;
                const esc = normFind.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                const re = new RegExp(esc + '(?![0-9a-fA-F])', 'gi');

                selectedBatchIndices.forEach(idx => {
                    const item = lastVectorBatchResults.results[idx];
                    if (!item || !item.svg_content) return;
                    if (re.test(item.svg_content)) {
                        item.svg_content = item.svg_content.replace(re, normReplace);
                        updateBatchCardDom(idx, item);
                        modifiedCount++;
                    }
                });

                if (modifiedCount > 0) {
                    showToast(`Đã thay thế màu ${normFind} ➜ ${normReplace} trên ${modifiedCount} file SVG!`, 'success');
                } else {
                    showToast(`Không tìm thấy màu ${normFind} trong các file đã chọn.`, 'info');
                }
            });
        }

        // Wire Tool C: Batch AI Palette Presets
        if (btnBatchApplyAiPalette && selBatchAiPalette) {
            btnBatchApplyAiPalette.addEventListener('click', () => {
                if (!lastVectorBatchResults || !lastVectorBatchResults.results || selectedBatchIndices.size === 0) {
                    showToast('Vui lòng chọn ít nhất 1 file SVG!', 'warning');
                    return;
                }

                const pKey = selBatchAiPalette.value;
                const palMap = {
                    cyberpunk: ['#00F2FE', '#4FACFE', '#FF007F', '#7928CA', '#06B6D4', '#9B51E0', '#FF5500'],
                    sunset: ['#FFAA00', '#FF5500', '#FF0055', '#990033', '#FFD200', '#FF8F00', '#EA580C'],
                    pastel: ['#FFB3BA', '#FFDFBA', '#FFFFBA', '#BAFFC9', '#BAE1FF', '#E8C5FF', '#FBCFE8'],
                    emerald: ['#10B981', '#059669', '#047857', '#065F46', '#34D399', '#6EE7B7', '#A7F3D0'],
                    monochrome: ['#FFFFFF', '#E2E8F0', '#94A3B8', '#475569', '#1E293B', '#0F172A', '#000000'],
                    luxury_gold: ['#FFD700', '#D4AF37', '#AA771C', '#85581A', '#FBBF24', '#F59E0B', '#B45309'],
                    synthwave: ['#FF007F', '#7928CA', '#00F2FE', '#FFE600', '#FF5E36', '#3B82F6', '#8B5CF6']
                };
                const targetPalette = palMap[pKey] || palMap.cyberpunk;

                pushBatchUndo();

                let modifiedCount = 0;
                selectedBatchIndices.forEach(idx => {
                    const item = lastVectorBatchResults.results[idx];
                    if (!item || !item.svg_content) return;

                    let svg = item.svg_content;
                    const allColors = getAllSvgHexColors(svg);
                    const primaryDarkTarget = targetPalette[0];
                    let nonDarkIdx = 1;

                    allColors.forEach(c => {
                        let mappedColor;
                        if (getHexLuminance(c) < 115) {
                            mappedColor = primaryDarkTarget;
                        } else {
                            mappedColor = targetPalette[nonDarkIdx % targetPalette.length];
                            nonDarkIdx++;
                        }
                        const esc = c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                        const re = new RegExp(esc + '(?![0-9a-fA-F])', 'gi');
                        svg = svg.replace(re, mappedColor.toUpperCase());
                    });

                    item.svg_content = svg;
                    updateBatchCardDom(idx, item);
                    modifiedCount++;
                });

                const pName = selBatchAiPalette.options[selBatchAiPalette.selectedIndex].text;
                showToast(`Đã áp dụng bảng màu AI "${pName}" lên ${modifiedCount} file SVG!`, 'success');
            });
        }

        // Wire Fresh Batch ZIP Download
        if (btnDownloadVectorBatchZip) {
            btnDownloadVectorBatchZip.addEventListener('click', async (e) => {
                if (!lastVectorBatchResults || !lastVectorBatchResults.results || lastVectorBatchResults.results.length === 0) return;
                
                e.preventDefault();
                try {
                    showToast('Đang đóng gói file ZIP chứa các bản SVG mới nhất...', 'info');
                    const itemsToZip = lastVectorBatchResults.results.map(r => ({
                        clean_filename: r.clean_filename,
                        svg_content: r.svg_content
                    }));
                    const resp = await fetch('/api/svg/zip-batch', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ items: itemsToZip })
                    });
                    const res = await resp.json();
                    if (res.status === 'success' && res.download_url) {
                        const a = document.createElement('a');
                        a.href = res.download_url;
                        a.download = res.filename || 'Batch_SVGs.zip';
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        showToast(`Đã tải xuống tệp ZIP (${res.count} file SVG)!`, 'success');
                    } else {
                        showToast(res.message || 'Lỗi khi tạo file ZIP', 'error');
                    }
                } catch (err) {
                    showToast('Lỗi tải ZIP: ' + err.message, 'error');
                }
            });
        }

        // Return to Batch Results Grid
        if (btnBackToBatchResults) {
            btnBackToBatchResults.addEventListener('click', () => {
                if (vectorResultWrapper) vectorResultWrapper.classList.add('hidden');
                if (vectorBatchResultsContainer) vectorBatchResultsContainer.classList.remove('hidden');
                if (lastVectorBatchResults && vectorStatusBadge) {
                    vectorStatusBadge.className = 'preview-badge badge-success';
                    vectorStatusBadge.textContent = `Hoàn thành (${lastVectorBatchResults.count} ảnh SVG)`;
                }
            });
        }

        // Save All Batch SVGs to Downloads
        if (btnSaveVectorBatchDownloads) {
            btnSaveVectorBatchDownloads.addEventListener('click', async () => {
                if (!lastVectorBatchResults || !lastVectorBatchResults.results || lastVectorBatchResults.results.length === 0) {
                    showToast('Chưa có danh sách tệp vector để lưu!', 'warning');
                    return;
                }

                try {
                    showToast('Đang lưu toàn bộ tệp vector vào thư mục Downloads...', 'info');
                    const resp = await fetch('/api/svg/save-batch-to-downloads', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ items: lastVectorBatchResults.results })
                    });
                    const res = await resp.json();
                    if (res.status === 'success') {
                        showToast(res.message || `Đã lưu thành công ${res.count} tệp vector vào Downloads!`, 'success');
                    } else {
                        showToast(res.message || 'Lỗi khi lưu tệp vào Downloads', 'error');
                    }
                } catch (err) {
                    showToast('Lỗi lưu hàng loạt: ' + err.message, 'error');
                }
            });
        }

        // Comparison Slider Dragger
        function initComparisonSlider() {
            if (!vectorComparisonStage || !vectorSvgOverlay || !vectorSliderDivider) return;

            let isDragging = false;

            const updateSlider = (clientX) => {
                const rect = vectorComparisonStage.getBoundingClientRect();
                let x = clientX - rect.left;
                if (x < 10) x = 10;
                if (x > rect.width - 10) x = rect.width - 10;
                const pct = (x / rect.width) * 100;

                vectorSvgOverlay.style.clipPath = `inset(0 0 0 ${pct}%)`;
                vectorSvgOverlay.style.webkitClipPath = `inset(0 0 0 ${pct}%)`;
                vectorSliderDivider.style.left = `${pct}%`;
            };

            vectorComparisonStage.onmousedown = (e) => {
                if (isBoxSelectMode) return;
                isDragging = true;
                updateSlider(e.clientX);
            };

            window.addEventListener('mousemove', (e) => {
                if (!isDragging) return;
                updateSlider(e.clientX);
            });

            window.addEventListener('mouseup', () => {
                isDragging = false;
            });

            // Touch support
            vectorComparisonStage.ontouchstart = (e) => {
                if (e.touches && e.touches[0]) {
                    isDragging = true;
                    updateSlider(e.touches[0].clientX);
                }
            };

            window.addEventListener('touchmove', (e) => {
                if (!isDragging || !e.touches || !e.touches[0]) return;
                updateSlider(e.touches[0].clientX);
            });

            window.addEventListener('touchend', () => {
                isDragging = false;
            });
        }

        // View Mode Toggles
        if (btnToggleCompareSlider && btnToggleVectorOnly) {
            btnToggleCompareSlider.addEventListener('click', () => {
                btnToggleCompareSlider.classList.add('active');
                btnToggleVectorOnly.classList.remove('active');
                if (vectorComparisonStage) vectorComparisonStage.classList.remove('hidden');
                if (vectorSingleStage) vectorSingleStage.classList.add('hidden');
            });

            btnToggleVectorOnly.addEventListener('click', () => {
                btnToggleVectorOnly.classList.add('active');
                btnToggleCompareSlider.classList.remove('active');
                if (vectorComparisonStage) vectorComparisonStage.classList.add('hidden');
                if (vectorSingleStage) vectorSingleStage.classList.remove('hidden');
            });
        }

        // Send generated vector to XML Editor
        if (btnSendToXmlEditor) {
            btnSendToXmlEditor.addEventListener('click', () => {
                const contentToSend = currentVectorSvgContent || (lastVectorResult && lastVectorResult.svg_content);
                if (!contentToSend) {
                    showToast('Chưa có mã vector để chuyển!', 'warning');
                    return;
                }
                switchSvgSubMode('xml');
                renderLiveSvg(contentToSend, true);
                showToast('Đã nạp mã vector (kèm màu sắc đã chỉnh) vào Bộ Soạn Thảo XML!', 'success');
            });
        }

        // Copy XML from Vector result
        if (btnCopyVectorXml) {
            btnCopyVectorXml.addEventListener('click', () => {
                const contentToCopy = currentVectorSvgContent || (lastVectorResult && lastVectorResult.svg_content);
                if (!contentToCopy) {
                    showToast('Chưa có mã vector để sao chép!', 'warning');
                    return;
                }
                navigator.clipboard.writeText(contentToCopy);
                showToast('Đã sao chép mã SVG XML (kèm màu sắc đã chỉnh)!', 'success');
            });
        }

        // Save Vector result to Downloads
        if (btnSaveVectorDownloads) {
            btnSaveVectorDownloads.addEventListener('click', async () => {
                if (!lastVectorResult || !lastVectorResult.filename) {
                    showToast('Chưa có tệp vector để lưu!', 'warning');
                    return;
                }
                try {
                    showToast('Đang lưu tệp vector vào Downloads...', 'info');
                    const fd = new FormData();
                    fd.append('filename', lastVectorResult.filename);
                    fd.append('custom_name', lastVectorResult.clean_filename);
                    const finalContent = currentVectorSvgContent || lastVectorResult.svg_content;
                    if (finalContent) {
                        fd.append('svg_content', finalContent);
                    }
                    const resp = await fetch('/api/svg/save-to-downloads', { method: 'POST', body: fd });
                    const res = await resp.json();
                    if (res.status === 'success') {
                        showToast(res.message || 'Đã lưu tệp vector vào thư mục Downloads!', 'success');
                    } else {
                        showToast(res.message || 'Lỗi lưu tệp', 'error');
                    }
                } catch (e) {
                    showToast('Lỗi lưu: ' + e.message, 'error');
                }
            });
        }
    }

    // Initialize SVG & Vector Studio
    initSvgStudio();

    initCoordinateInspector();

    // ==========================================
    // UNIFIED DATA WAREHOUSE CLIENT LOGIC
    // ==========================================
    function initDataWarehouse() {
        const whSearchInput = document.getElementById('whSearchInput');
        const whFilterRole = document.getElementById('whFilterRole');
        const whFilterExt = document.getElementById('whFilterExt');
        const whFilterModule = document.getElementById('whFilterModule');
        const whSortBy = document.getElementById('whSortBy');
        const btnWhFavOnly = document.getElementById('btnWhFavOnly');
        const btnWhSync = document.getElementById('btnWhSync');
        const whAssetsGrid = document.getElementById('whAssetsGrid');
        const whEmptyState = document.getElementById('whEmptyState');
        const btnWhPrevPage = document.getElementById('btnWhPrevPage');
        const btnWhNextPage = document.getElementById('btnWhNextPage');
        const whPageInfo = document.getElementById('whPageInfo');

        const whDetailModal = document.getElementById('whDetailModal');
        const btnCloseWhModal = document.getElementById('btnCloseWhModal');
        const whModalTitle = document.getElementById('whModalTitle');
        const whModalSub = document.getElementById('whModalSub');
        const whModalPreviewImg = document.getElementById('whModalPreviewImg');
        const whMetaRole = document.getElementById('whMetaRole');
        const whMetaDim = document.getElementById('whMetaDim');
        const whMetaSize = document.getElementById('whMetaSize');
        const whMetaIngestCount = document.getElementById('whMetaIngestCount');
        const whMetaCreated = document.getElementById('whMetaCreated');
        const whMetaTagsInput = document.getElementById('whMetaTagsInput');
        const whMetaNotesInput = document.getElementById('whMetaNotesInput');
        const btnWhSaveMeta = document.getElementById('btnWhSaveMeta');
        const btnWhModalDownload = document.getElementById('btnWhModalDownload');
        const btnWhModalDelete = document.getElementById('btnWhModalDelete');
        const whLineageList = document.getElementById('whLineageList');

        let whPageOffset = 0;
        const whPageLimit = 24;
        let whFavOnly = false;
        let currentModalAssetId = null;
        let searchTimer = null;

        async function loadStats() {
            try {
                const resp = await fetch('/api/warehouse/stats');
                const res = await resp.json();
                if (res.status !== 'success') return;
                const s = res.data;
                const elTotal = document.getElementById('whKpiTotalAssets');
                const elSplit = document.getElementById('whKpiSplit');
                const elStor = document.getElementById('whKpiStorageMb');
                const elIng = document.getElementById('whKpiIngests');
                const elDedup = document.getElementById('whKpiDedupMb');
                const elJobs = document.getElementById('whKpiJobs');
                const elAvg = document.getElementById('whKpiAvgDur');

                if (elTotal) elTotal.textContent = (s.total_assets || 0).toLocaleString();
                if (elSplit) elSplit.textContent = `${s.total_uploads || 0} Upload · ${s.total_outputs || 0} Output`;
                if (elStor) elStor.textContent = `${s.total_storage_mb || 0} MB`;
                if (elIng) elIng.textContent = `${s.total_ingests || 0} lượt nạp`;
                if (elDedup) elDedup.textContent = `${s.dedup_saved_mb || 0} MB`;
                if (elJobs) elJobs.textContent = (s.total_jobs || 0).toLocaleString();
                if (elAvg) elAvg.textContent = `TB: ${s.avg_duration_sec || 0}s / job`;
            } catch (e) {
                console.warn('Warehouse stats error:', e);
            }
        }

        async function loadAssets() {
            if (!whAssetsGrid) return;
            const params = new URLSearchParams({
                q: whSearchInput ? whSearchInput.value.trim() : '',
                role: whFilterRole ? whFilterRole.value : '',
                file_ext: whFilterExt ? whFilterExt.value : '',
                module_key: whFilterModule ? whFilterModule.value : '',
                sort_by: whSortBy ? whSortBy.value : 'newest',
                favorite: whFavOnly ? 'true' : 'false',
                limit: String(whPageLimit),
                offset: String(whPageOffset)
            });

            try {
                const resp = await fetch(`/api/warehouse/assets?${params.toString()}`);
                const res = await resp.json();
                if (res.status !== 'success') return;
                const { total, items } = res.data;

                whAssetsGrid.innerHTML = '';
                if (!items || items.length === 0) {
                    if (whEmptyState) whEmptyState.classList.remove('hidden');
                } else {
                    if (whEmptyState) whEmptyState.classList.add('hidden');
                    items.forEach((item) => {
                        const card = document.createElement('div');
                        card.className = 'wh-asset-card';
                        const thumbUrl = item.thumbnail_url || item.url_path;
                        const roleCls = item.asset_role === 'upload' ? 'wh-role-upload' : 'wh-role-output';
                        const roleLbl = item.asset_role === 'upload' ? 'UPLOAD' : 'OUTPUT';
                        const dimTxt = (item.width && item.height) ? `${item.width}×${item.height}` : 'N/A';
                        const favIcon = item.is_favorite ? 'fa-solid fa-star text-amber' : 'fa-regular fa-star';

                        card.innerHTML = `
                            <div class="wh-card-thumb bg-checkerboard">
                                <img src="${thumbUrl}" alt="${item.original_filename}" loading="lazy">
                                <span class="wh-role-badge ${roleCls}">${roleLbl}</span>
                                <span class="wh-ext-badge">${(item.file_ext || '').toUpperCase().replace('.', '')}</span>
                            </div>
                            <div class="wh-card-body">
                                <div class="wh-card-name" title="${item.original_filename}">${item.original_filename}</div>
                                <div class="wh-card-meta">
                                    <span>${dimTxt} · ${item.file_size_kb} KB</span>
                                    <span>${item.ingest_count > 1 ? `×${item.ingest_count}` : (item.source_module || '')}</span>
                                </div>
                                <div class="wh-card-actions">
                                    <button type="button" class="btn-tool-outline btn-tool-sm btn-wh-fav" title="Yêu thích">
                                        <i class="${favIcon}"></i>
                                    </button>
                                    <button type="button" class="btn-tool-outline btn-tool-sm btn-wh-lineage" title="Chi tiết & Truy vết nguồn gốc">
                                        <i class="fa-solid fa-diagram-project text-cyan"></i> Truy vết
                                    </button>
                                    <a href="${item.url_path}" download="${item.original_filename}" class="btn-tool-outline btn-tool-sm" title="Tải về">
                                        <i class="fa-solid fa-download"></i>
                                    </a>
                                </div>
                            </div>
                        `;

                        card.querySelector('.wh-card-thumb').addEventListener('click', () => openAssetModal(item.asset_id));
                        card.querySelector('.btn-wh-lineage').addEventListener('click', () => openAssetModal(item.asset_id));
                        card.querySelector('.btn-wh-fav').addEventListener('click', async () => {
                            const newFav = !item.is_favorite;
                            await fetch(`/api/warehouse/assets/${item.asset_id}/meta`, {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({ is_favorite: newFav })
                            });
                            loadAssets();
                            loadStats();
                        });

                        whAssetsGrid.appendChild(card);
                    });
                }

                const curPage = Math.floor(whPageOffset / whPageLimit) + 1;
                const totalPages = Math.max(1, Math.ceil(total / whPageLimit));
                if (whPageInfo) whPageInfo.textContent = `Trang ${curPage} / ${totalPages} (${total} mục)`;
                if (btnWhPrevPage) btnWhPrevPage.disabled = whPageOffset <= 0;
                if (btnWhNextPage) btnWhNextPage.disabled = (whPageOffset + whPageLimit) >= total;
            } catch (e) {
                console.warn('Warehouse query error:', e);
            }
        }

        async function openAssetModal(assetId) {
            try {
                const resp = await fetch(`/api/warehouse/assets/${assetId}`);
                const res = await resp.json();
                if (res.status !== 'success') return;
                const { asset, downstream_jobs, upstream_jobs } = res.data;
                currentModalAssetId = asset.asset_id;

                if (whModalTitle) whModalTitle.innerHTML = `<i class="fa-solid fa-diagram-project text-cyan"></i> ${asset.original_filename}`;
                if (whModalSub) whModalSub.textContent = `ID: ${asset.asset_id} · SHA-256: ${asset.sha256}`;
                if (whModalPreviewImg) whModalPreviewImg.src = asset.url_path || asset.thumbnail_url;
                if (whMetaRole) whMetaRole.textContent = asset.asset_role === 'upload' ? 'Ảnh Tải Lên (Upload)' : 'Kết Quả Xử Lý (Output)';
                if (whMetaDim) whMetaDim.textContent = (asset.width && asset.height) ? `${asset.width} × ${asset.height} (${asset.aspect_ratio || ''})` : 'N/A';
                if (whMetaSize) whMetaSize.textContent = `${asset.file_size_kb} KB`;
                if (whMetaIngestCount) whMetaIngestCount.textContent = `${asset.ingest_count} lần`;
                if (whMetaCreated) whMetaCreated.textContent = asset.created_at;
                if (whMetaTagsInput) whMetaTagsInput.value = asset.tags || '';
                if (whMetaNotesInput) whMetaNotesInput.value = asset.notes || '';
                if (btnWhModalDownload) {
                    btnWhModalDownload.href = asset.url_path;
                    btnWhModalDownload.setAttribute('download', asset.original_filename);
                }

                if (whLineageList) {
                    const parts = [];
                    (upstream_jobs || []).forEach((j) => {
                        parts.push(`
                            <div class="wh-lineage-item">
                                <div><span class="badge-mini">NGUỒN GỐC</span> <strong>${j.in_filename || 'Input'}</strong> → <em>${j.module_name || j.module_key}</em> (${j.preset_or_model || 'default'})</div>
                                <span style="color:#94a3b8">${j.duration_sec}s · ${j.created_at}</span>
                            </div>
                        `);
                    });
                    (downstream_jobs || []).forEach((j) => {
                        parts.push(`
                            <div class="wh-lineage-item">
                                <div><span class="badge-mini" style="background:rgba(16,185,129,0.2);color:#34d399;">ĐẦU RA</span> <em>${j.module_name || j.module_key}</em> (${j.preset_or_model || 'default'}) → <strong>${j.out_filename || 'Output'}</strong></div>
                                <a href="${j.out_url || '#'}" target="_blank" style="color:#38bdf8;font-size:11px;">Mở kết quả</a>
                            </div>
                        `);
                    });
                    whLineageList.innerHTML = parts.length > 0
                        ? parts.join('')
                        : '<div style="font-size:12px;color:#94a3b8;">Chưa có liên kết job xử lý (dữ liệu được đồng bộ từ thư mục).</div>';
                }

                if (whDetailModal) whDetailModal.classList.remove('hidden');
            } catch (e) {
                showToast('Không thể tải chi tiết tài nguyên!', 'error');
            }
        }

        if (btnCloseWhModal && whDetailModal) {
            btnCloseWhModal.addEventListener('click', () => whDetailModal.classList.add('hidden'));
        }

        if (btnWhSaveMeta) {
            btnWhSaveMeta.addEventListener('click', async () => {
                if (!currentModalAssetId) return;
                const resp = await fetch(`/api/warehouse/assets/${currentModalAssetId}/meta`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        tags: whMetaTagsInput ? whMetaTagsInput.value : '',
                        notes: whMetaNotesInput ? whMetaNotesInput.value : ''
                    })
                });
                const res = await resp.json();
                if (res.status === 'success') {
                    showToast('Đã lưu Tags & Ghi chú vào Kho Dữ Liệu!', 'success');
                    loadAssets();
                }
            });
        }

        if (btnWhModalDelete) {
            btnWhModalDelete.addEventListener('click', async () => {
                if (!currentModalAssetId) return;
                const resp = await fetch(`/api/warehouse/assets/${currentModalAssetId}`, { method: 'DELETE' });
                const res = await resp.json();
                if (res.status === 'success') {
                    if (whDetailModal) whDetailModal.classList.add('hidden');
                    showToast('Đã xóa bản ghi khỏi Kho Dữ Liệu!', 'info');
                    loadAssets();
                    loadStats();
                }
            });
        }

        if (btnWhSync) {
            btnWhSync.addEventListener('click', async () => {
                btnWhSync.disabled = true;
                showToast('Đang quét ETL toàn bộ thư mục uploads/ và outputs/...', 'info');
                try {
                    const resp = await fetch('/api/warehouse/sync', { method: 'POST' });
                    const res = await resp.json();
                    if (res.status === 'success') {
                        const s = res.sync;
                        showToast(`Đồng bộ xong ${s.scanned} tệp: thêm mới ${s.newly_ingested}, chống trùng ${s.deduped_existing} (${s.duration_sec}s)!`, 'success');
                        whPageOffset = 0;
                        loadStats();
                        loadAssets();
                    }
                } finally {
                    btnWhSync.disabled = false;
                }
            });
        }

        [whFilterRole, whFilterExt, whFilterModule, whSortBy].forEach((el) => {
            if (el) el.addEventListener('change', () => { whPageOffset = 0; loadAssets(); });
        });
        if (whSearchInput) {
            whSearchInput.addEventListener('input', () => {
                clearTimeout(searchTimer);
                searchTimer = setTimeout(() => { whPageOffset = 0; loadAssets(); }, 250);
            });
        }
        if (btnWhFavOnly) {
            btnWhFavOnly.addEventListener('click', () => {
                whFavOnly = !whFavOnly;
                btnWhFavOnly.classList.toggle('btn-box-select-active', whFavOnly);
                whPageOffset = 0;
                loadAssets();
            });
        }
        if (btnWhPrevPage) {
            btnWhPrevPage.addEventListener('click', () => {
                whPageOffset = Math.max(0, whPageOffset - whPageLimit);
                loadAssets();
            });
        }
        if (btnWhNextPage) {
            btnWhNextPage.addEventListener('click', () => {
                whPageOffset += whPageLimit;
                loadAssets();
            });
        }

        window.refreshDataWarehouse = () => {
            loadStats();
            loadAssets();
        };
    }

    initDataWarehouse();
});





