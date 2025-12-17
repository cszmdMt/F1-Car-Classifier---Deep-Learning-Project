# F1 Car Classifier - Deep Learning Project (MobileNetV2)

## [HU] Részletes Projekt Dokumentáció

Ez a projekt egy fejlett gépi látáson (Computer Vision) alapuló rendszert valósít meg, amely képes azonosítani a különböző Formula 1-es csapatok versenyautóit. A megoldás a **Deep Learning** (mélytanulás) és a **Transfer Learning** (transzfer tanulás) módszereit ötvözi, hogy minimális tanítási idő mellett maximális pontosságot érjen el.

### 📚 Alkalmazott Technológiák és Könyvtárak

A projekt nem véletlenszerűen választott eszközöket használ. Minden könyvtárnak specifikus célja van a hatékonyság növelésében:

* **TensorFlow & Keras**: Az ipari standard keretrendszer a neurális hálók építéséhez. A Keras magas szintű API-t biztosít, ami lehetővé teszi a rétegek (Layers) legózásszerű összeillesztését.
* **OpenCV (cv2)**: A világ leggyorsabb képfeldolgozó könyvtára. Ezt használjuk a nyers pixeladatok manipulálására (pl. átméretezés, színtér konverzió), mert a Python natív ciklusai túl lassúak lennének több ezer képhez.
* **Scikit-learn**: Bár ez nem deep learning könyvtár, a klasszikus gépi tanulási algoritmusai (mint az `IsolationForest`) verhetetlenek az adat-előfeldolgozásban és anomália-szűrésben.
* **Seaborn & Matplotlib**: A modell nem "fekete doboz". Látnunk kell, hol hibázik. Ezek a könyvtárak vizualizálják a tanulási görbéket és a tévesztési mátrixot.

---

### 🧬 Jellemzők (Features) és Kiválasztásuk Oka

A modell nem csak "vakon" kapja a képeket. A bemeneti adatokat specifikus jellemzőkké alakítottuk:

1.  **Bemeneti Képméret (224x224 pixel)**:
    * *Miért pont ennyi?* Ez a MobileNetV2 architektúra natív, optimális felbontása. Ha ennél kisebbre vesszük a képet, elvesznek a fontos apró részletek (pl. szárnyvégek, logók). Ha nagyobbra, az feleslegesen növeli a számítási időt anélkül, hogy érdemben javítaná a pontosságot.
2.  **Normalizált Pixelértékek (0-1 tartomány)**:
    * *Miért?* A nyers képek 0-255 közötti értékeket tartalmaznak. A neurális hálók matematikai optimalizálása (gradiens ereszkedés) azonban sokkal stabilabb és gyorsabb, ha kicsi, 0 és 1 közötti lebegőpontos számokkal dolgozunk.
3.  **Augmentált Jellemzők (Data Augmentation)**:
    * *Miért?* A tanítás közben a képeket véletlenszerűen forgatjuk, tükrözzük és nagyítjuk. Ezzel mesterségesen új jellemzőket hozunk létre. Ez arra kényszeríti a modellt, hogy az autó *szerkezetét* figyelje, ne pedig azt, hogy "ha a bal sarokban van egy piros folt, akkor az Ferrari".

---

### ⚙️ Miért írtunk saját osztályt (`DataGenerator`) a tanításhoz?

A projekt egyik legfontosabb technikai eleme, hogy nem a beépített egyszerű betöltőt, hanem egy saját, `tf.keras.utils.Sequence`-ből származtatott osztályt használtunk az optimalizáláshoz (tanításhoz).

**Ennek 3 kritikus oka van:**

1.  **Memória-hatékonyság (Lazy Loading)**:
    * Ahelyett, hogy egyszerre töltenénk be az összes képet a RAM-ba (ami egy nagy adatbázisnál azonnal lefagyasztaná a gépet), a saját osztályunk **"on-the-fly"** dolgozik. Mindig csak az aktuális tanulási körhöz szükséges 32 db képet (batch) tölti be a lemezről, feldolgozza, átadja a GPU-nak, majd el is dobja a memóriából.
2.  **Pandas Integráció**:
    * Mivel az adattisztítást (IsolationForest, sötét képek szűrése) egy Pandas DataFrame-ben végeztük, a saját osztály lehetővé tette, hogy közvetlenül ezt a tisztított táblázatot használjuk mankóként. Nem kellett a fájlokat fizikailag új mappákba másolgatni a merevlemezen, elég volt a DataFrame-et átadni a generátornak.
3.  **Szálbiztos Működés és Kontroll**:
    * A saját osztály garantálja a biztonságos párhuzamosítást. Pontosan kontrollálni tudjuk, hogy minden epoch végén újrakeverje (shuffle) az adatokat, ami elengedhetetlen a hatékony tanuláshoz, hogy a modell ne tanulja meg a képek sorrendjét.

---

### 🛠️ A Működés Részletes Magyarázata (Pipeline)

A rendszer további három fő fázisból áll:

#### 1. Fázis: Intelligens Adattisztítás (Data Preprocessing)
A legtöbb AI projekt ott bukik el, hogy "szemetet" táplálnak a hálóba. Mi ezt megakadályozzuk.

* **Kicsomagolás (`zipfile`)**: A Google Drive I/O műveletei lassúak. A ZIP fájl memóriába vagy helyi lemezre történő kicsomagolása drasztikusan felgyorsítja az adatok elérését a tanítás során.
* **Anomália Detektálás (`IsolationForest`)**:
    * *Miért?* Az adathalmazban lehetnek olyan képek, amik nem autók (pl. egy dobogós ünneplés, egy logó vagy egy üres pálya). Ha a hálózat ezeket is "megtanulja" autóként, az rontja a pontosságot.
    * *Hogyan működik?* Az algoritmus statisztikai alapon megvizsgálja a képek eloszlását. A "többségtől" eltérő mintázatú képeket (outliereket) elkülöníti és eltávolítja.
* **Fényerősség-ellenőrzés**:
    * *A probléma:* A túl sötét (éjszakai futam rossz fényviszonyokkal) vagy kiégett képek nem hordoznak hasznos információt.
    * *A megoldás:* A HSV színtér `Value` (fényerő) csatornájának átlagát vizsgáljuk. Ha ez egy küszöbérték alatt van, a képet eldobjuk.

#### 2. Fázis: A Neurális Háló Architektúrája (Model Architecture)
Nem a nulláról építünk hálót, hanem a **MobileNetV2**-t használjuk alapnak.

* **Transfer Learning (Transzfer Tanulás)**:
    * *Koncepció:* A MobileNetV2-t a Google már betanította az ImageNet adatbázison. A modell alsó rétegei már "tudják", hogy néz ki egy kör, egy egyenes vagy egy kerék. Mi ezt a "tudást" vesszük kölcsön.
    * *Include_top=False:* Levágjuk a modell eredeti kimenetét, hogy a helyére illeszthessük a saját F1-es osztályozónkat.
* **Data Augmentation (Adatbővítés)**:
    * A képek véletlenszerű forgatásával és tükrözésével a modell kénytelen az *autó jellemzőire* figyelni, nem a kép hátterére.
* **GlobalAveragePooling2D (GAP)**:
    * *Miért nem Flatten?* A GAP réteg minden egyes jellemző-térképnek (feature map) csak az átlagát veszi. Ez drasztikusan tömöríti az információt, csökkenti a túltanulás (overfitting) esélyét, és megtartja a térbeli invarianciát.
* **Dropout Réteg**:
    * Ez a "felejtés művészete". A tanítás közben véletlenszerűen kikapcsoljuk a neuronok egy részét (pl. 20%-át), ami robusztusabbá teszi a modellt.
* **Dense Output (Softmax)**:
    * Az utolsó réteg valószínűségekké alakítja a kimenetet (pl. 80% Ferrari, 20% egyéb).

#### 3. Fázis: Tanítás és Optimalizáció
* **Loss Function**: `Sparse Categorical Crossentropy` (egymást kizáró kategóriákhoz).
* **Optimizer (Adam)**: Adaptív optimalizáló a gyors konvergenciáért.
* **EarlyStopping (Korai Leállás)**: Leállítja a tanítást, ha a modell már nem javul, megakadályozva a túltanulást.

---
---

## [EN] Detailed Project Documentation

This project implements an advanced Computer Vision system capable of identifying various Formula 1 racing cars. The solution combines **Deep Learning** and **Transfer Learning** techniques to achieve maximum accuracy with minimal training time.

### 📚 Technologies and Libraries Used

The tools were not chosen randomly; each serves a specific purpose in maximizing efficiency:

* **TensorFlow & Keras**: The industry-standard framework for building neural networks. Keras provides a high-level API allowing for LEGO-like assembly of layers.
* **OpenCV (cv2)**: The world's fastest image processing library. Used for raw pixel manipulation (resizing, color conversion) where Python's native loops would be too slow.
* **Scikit-learn**: While not a deep learning library, its classic ML algorithms (like `IsolationForest`) are unbeatable for data preprocessing and anomaly filtering.
* **Seaborn & Matplotlib**: The model isn't a "black box". We need to see where it fails. These libraries visualize learning curves and confusion matrices.

---

### 🧬 Features and Selection Rationale

The model uses specifically engineered features:

1.  **Input Image Size (224x224 pixels)**:
    * *Why?* This is the native, optimal resolution for MobileNetV2. Smaller images lose critical details (winglets, logos), while larger images exponentially increase computational cost without significant accuracy gains.
2.  **Normalized Pixel Values (0-1 range)**:
    * *Why?* Neural networks converge faster and more stably when dealing with small floating-point numbers rather than raw 0-255 pixel intensities.
3.  **Augmented Features**:
    * *Why?* Real-time rotation, flipping, and zooming create artificial variations. This forces the model to learn the *structure* of the car rather than memorizing specific pixel arrangements or backgrounds.

---

### ⚙️ Why did we use a Custom Class (`DataGenerator`) for Optimization?

A critical technical component is the custom class derived from `tf.keras.utils.Sequence`, used instead of standard data loaders.

**There are 3 main reasons for this:**

1.  **Memory Efficiency (Lazy Loading)**:
    * Instead of loading the entire dataset into RAM at once (which would crash the system with large datasets), our custom class works **"on-the-fly"**. It loads only the necessary batch of images (e.g., 32) from the disk, processes them, feeds them to the GPU, and then frees the memory.
2.  **Pandas Integration**:
    * Since data cleaning (IsolationForest, removing dark images) was done in a Pandas DataFrame, the custom class allowed us to feed this cleaned dataframe directly to the model. We didn't need to physically move files into separate folders on the disk.
3.  **Thread Safety and Control**:
    * The custom class ensures safe multiprocessing. It gives us precise control to shuffle the data at the end of every epoch, which is crucial to prevent the model from learning the order of the images.

---

### 🛠️ Detailed Pipeline Explanation

The system consists of three main phases:

#### Phase 1: Intelligent Data Preprocessing
Most AI projects fail due to "garbage" being fed into the network. We prevent this.

* **Extraction (`zipfile`)**: Google Drive I/O operations are slow. Extracting the ZIP file to memory or local disk drastically speeds up data access during training.
* **Anomaly Detection (`IsolationForest`)**:
    * *Why?* The dataset may contain images that aren't cars (e.g., podium celebrations, logos). If the network "learns" these as cars, accuracy drops.
    * *How?* The algorithm examines image distribution statistically. Images with patterns differing from the "majority" (outliers) are isolated and removed.
* **Brightness Check**:
    * *The Problem:* Images that are too dark or overexposed carry no useful information.
    * *The Solution:* We check the average `Value` (brightness) in the HSV color space. If below a threshold, the image is discarded.

#### Phase 2: Neural Network Architecture
We don't build from scratch; we use **MobileNetV2** as a foundation.

* **Transfer Learning**:
    * *Concept:* MobileNetV2 is pre-trained by Google on the ImageNet database. We borrow its knowledge of shapes and textures and only train the final layers for F1 cars.
    * *Include_top=False:* We cut off the original output to attach our custom F1 classifier.
* **Data Augmentation**:
    * *RandomFlip & RandomRotation:* Forces the model to focus on *car features*, not the background or pixel order.
* **GlobalAveragePooling2D (GAP)**:
    * *Why not Flatten?* GAP takes the average of each feature map. This drastically compresses information, reduces overfitting, and maintains spatial invariance.
* **Dropout Layer**:
    * The "art of forgetting". Randomly deactivates neurons during training to make the model more robust.
* **Dense Output (Softmax)**:
    * Converts outputs into probabilities (e.g., 80% Ferrari, 20% Other).

#### Phase 3: Training and Optimization
* **Loss Function**: `Sparse Categorical Crossentropy` (for mutually exclusive classes).
* **Optimizer (Adam)**: Adaptive learning rate for faster convergence.
* **EarlyStopping**: Stops training if the model stops improving to prevent overlearning.
