import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

data_dir = "Data"

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

train = datagen.flow_from_directory(
    data_dir,
    target_size=(300, 300),
    batch_size=16,
    subset='training'
)
val = datagen.flow_from_directory(
    data_dir,
    target_size=(300, 300),
    batch_size=16,
    subset='validation'
)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(300, 300, 3), include_top=False, weights='imagenet'
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train.num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train, validation_data=val, epochs=40)
model.save('sign_to_speech_model.h5')
print("✅ Model saved as sign_to_speech_model.h5")
