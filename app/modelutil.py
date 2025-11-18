import os 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Conv3D, LSTM, Dense, Dropout, Bidirectional, MaxPool3D, Activation, Reshape, SpatialDropout3D, BatchNormalization, TimeDistributed, Flatten

def load_model() -> Sequential: 
    model = Sequential()

    model.add(Conv3D(128, 3, input_shape=(75,46,140,1), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(256, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(75, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(TimeDistributed(Flatten()))

    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True), name='bilstm_1'))
    model.add(Dropout(0.5, name='dropout_1'))

    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True), name='bilstm_2'))
    model.add(Dropout(0.5, name='dropout_2'))

    model.add(Dense(41, kernel_initializer='he_normal', activation='softmax', name='output_dense'))

    # For TF checkpoints
    status = model.load_weights(os.path.join('..','models','checkpoint'))
    status.expect_partial()  # tells TF: "I know some variables aren't here, it's fine"


    return model