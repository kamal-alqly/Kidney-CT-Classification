<div dir="rtl" align="right">

# تصنيف أمراض الكلى باستخدام VGG16

مشروع ذكاء اصطناعي وتعلم عميق لتصنيف صور الكلى إلى أربع فئات وهي الكيسة الكلوية والطبيعي والحصوة الكلوية والورم الكلوي، بمقاس صورة 224 في 224 وحجم دفعة 32، بالاعتماد على نموذج VGG16 عبر نقل التعلم والضبط الدقيق في TensorFlow وKeras، مع تقييم الأداء على مجموعة التحقق وتوفير واجهة تفاعلية عبر Gradio لتجربة التنبؤ مباشرة.

## ما الذي يفعله المشروع
يستقبل المشروع صورة للكلى ويقوم بتجهيزها وتوحيد مقاسها إلى 224 في 224 وتطبيق المعالجة الخاصة بنموذج VGG16، ثم يمررها عبر النموذج المدرب لحساب نسب الاحتمالات للفئات الأربع وهي الكيسة الكلوية والطبيعي والحصوة الكلوية والورم الكلوي، ويعرض النتيجة ونسبة الثقة عبر واجهة Gradio التفاعلية.

## سياسة تقسيم البيانات ونزاهة الاختبار
- مجموعة التدريب استخدمت لتدريب النموذج بحجم دفعة 32 مع تنويع البيانات لزيادة قدرة النموذج على التعميم.
- مجموعة التحقق استخدمت لمتابعة التدريب وحفظ أفضل وزن للنموذج، ولحساب المقاييس النهائية للتقييم على 800 صورة بواقع 200 صورة لكل فئة.
- مجموعة الاختبار بقيت دون أي لمس أو استدعاء طوال مراحل التدريب والضبط والتقييم لضمان نزاهة النتائج وعدم تسريب البيانات.

## خطوات بناء وتدريب النموذج
- إعداد البيئة وتشغيل الأكواد في بيئة Jupyter على جهاز محلي مزود بكرت شاشة NVIDIA مع تسريع المعالج الرسومي.
- استخدام نموذج VGG16 الأساسي بأوزان ImageNet وبدون الطبقات العلوية، بمقاس إدخال 224 في 224 في 3 وحجم دفعة 32.
- تنفيذ المرحلة الأولى بتجميد طبقات VGG16 وتدريب الطبقات العلوية للتصنيف مع التجميع العام والتطبيع الدفعي والتسرب والطبقة النهائية للفئات الأربع.
- تنفيذ المرحلة الثانية بالضبط الدقيق لفك تجميد آخر 6 طبقات من VGG16 بمعدل تعلم منخفض 0.00001 مع حفظ أفضل نموذج ونقاط التحقق والتوقف المبكر وخفض معدل التعلم تلقائيا.

## نتائج التقييم على مجموعة التحقق فقط (800 صورة)
بعد إعادة تشغيل البيئة والتأكد من صفاء الذاكرة، تم تقييم النموذج المحفوظ على مجموعة التحقق فقط وحقق دقة إجمالية بلغت 99.25 بالمئة بإصابة 794 صورة من أصل 800 صورة، ومتوسط عام 0.9925.

| الفئة | الدقة | الاستدعاء | الدرجة التوافقية | عدد الصور |
| :--- | :---: | :---: | :---: | :---: |
| الكيسة الكلوية | 0.9949 | 0.9850 | 0.9899 | 200 |
| الطبيعي | 0.9950 | 0.9950 | 0.9950 | 200 |
| الحصوة الكلوية | 0.9900 | 0.9950 | 0.9925 | 200 |
| الورم الكلوي | 0.9900 | 0.9950 | 0.9925 | 200 |

## ملخص مصفوفة الالتباس على مجموعة التحقق
- الكيسة الكلوية: 197 صورة صحيحة، وذهبت صورتان إلى الحصوة الكلوية وصورة واحدة إلى الورم الكلوي.
- الطبيعي: 199 صورة صحيحة، وذهبت صورة واحدة إلى الورم الكلوي.
- الحصوة الكلوية: 199 صورة صحيحة، وذهبت صورة واحدة إلى الكيسة الكلوية.
- الورم الكلوي: 199 صورة صحيحة من أصل 200 صورة.

## تنظيم ملفات المشروع والرفع على GitHub
- ملف أو دفتر التدريب: يحتوي على تجهيز البيانات والتدريب على مرحلتين وحفظ النموذج.
- ملف التقييم: يحمل النموذج المحفوظ ويقيمه على مجموعة التحقق فقط ويطبع تقرير التصنيف ويرسم مصفوفة الالتباس.
- ملف التطبيق: يشغل واجهة Gradio التفاعلية لرفع صورة وعرض الفئة المتوقعة ونسب الاحتمالات.
- ملف المتطلبات: يحدد المكتبات المطلوبة لتشغيل المشروع.
- ملف التجاهل: يستبعد مجلد البيانات وملفات الأوزان الكبيرة لأن حجم ملف النموذج المحفوظ يقارب 129 ميجابايت وهو أكبر من حد الرفع المباشر في GitHub البالغ 100 ميجابايت، كما يستبعد الملفات والمجلدات المؤقتة.
- ملف الشرح: هذا الملف الذي يوضح فكرة المشروع وخطواته ونتائجه وتنظيمه.

## تنبيه
هذا المشروع معد لأغراض تعليمية وبحثية وتطبيقية في الذكاء الاصطناعي، ولا يعد بديلا عن التشخيص الطبي المتخصص أو رأي الطبيب المختص.

</div>

---

<div dir="ltr" align="left">

# Kidney Disease Classification Using VGG16

A deep learning project for classifying kidney images into four classes (**Cyst**, **Normal**, **Stone**, **Tumor**) at **224x224** input size and **BATCH_SIZE = 32** using **VGG16** transfer learning and fine-tuning in **TensorFlow / Keras**, complete with validation evaluation and an interactive **Gradio** interface.

## What the Project Does
The project takes a kidney image, resizes it to **224x224**, applies `VGG16` preprocessing, passes it through the trained model to compute class probabilities across **Cyst**, **Normal**, **Stone**, and **Tumor**, and displays the predicted class and confidence scores in an interactive **Gradio** app.

## Dataset Split Policy & Test Integrity
- **Training (`train`)**: Used to train the model with `BATCH_SIZE = 32` and data augmentation to improve generalization.
- **Validation (`validation`)**: Used to monitor training, save the best weights, and compute final evaluation metrics across **800** images (**200** per class).
- **Test (`test`)**: Kept completely untouched during training, fine-tuning, and validation reporting to prevent data leakage.

## Model Architecture & Training Steps
- **Environment**: Executed in a **Jupyter** notebook on a local machine equipped with an NVIDIA GPU.
- **Base Model**: `VGG16` pretrained on `ImageNet` (`include_top=False`) with `(224, 224, 3)` input shape and `BATCH_SIZE = 32`.
- **Stage 1 (Frozen Base)**: Trained the top classification head (`GlobalAveragePooling2D`, `BatchNormalization`, `Dense(256, relu)`, `Dropout(0.4)`, and `Dense(4, softmax)`).
- **Stage 2 (Fine-Tuning)**: Unfroze the last **6** layers of `VGG16` with a low learning rate (`1e-5`), using `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau` to save the best model.

## Validation Results (`validation` Only — 800 Images)
After restarting the kernel and ensuring a clean memory state, the saved model was evaluated on `validation` only, achieving **99.25%** validation accuracy (**794 / 800** correct predictions) and **0.9925** macro/weighted F1-score.

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Cyst** | 0.9949 | 0.9850 | 0.9899 | 200 |
| **Normal** | 0.9950 | 0.9950 | 0.9950 | 200 |
| **Stone** | 0.9900 | 0.9950 | 0.9925 | 200 |
| **Tumor** | 0.9900 | 0.9950 | 0.9925 | 200 |

## Confusion Matrix Summary (`validation`)
- **Cyst**: 197 correct (2 misclassified as `Stone`, 1 as `Tumor`).
- **Normal**: 199 correct (1 misclassified as `Tumor`).
- **Stone**: 199 correct (1 misclassified as `Cyst`).
- **Tumor**: 199 correct out of 200.

## Project Structure & GitHub Upload Notes
- **Training Notebook / Script**: Handles dataset loading, two-stage `VGG16` training, and saving the best model.
- **`evaluate.py`**: Loads the saved model, evaluates on `validation` only, and outputs the `Classification Report` and `Confusion Matrix`.
- **`app.py`**: Launches the interactive `Gradio` interface for uploading an image and viewing predictions and probabilities.
- **`requirements.txt`**: Lists the required Python packages.
- **`.gitignore`**: Excludes `dataset/`, large `*.h5` files (since the saved model is ~129 MB, exceeding GitHub's 100 MB standard upload limit), and temporary/cache files.
- **`README.md`**: Full bilingual project documentation.

## Disclaimer
This project is intended for educational and research purposes only and is not a substitute for professional medical diagnosis.

</div>
