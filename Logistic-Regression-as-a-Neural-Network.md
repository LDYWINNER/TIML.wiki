- Binary Classification
    - We can loop over the entire training set without using an explicit for loop
    - When we organize the computation of a NN, usually we have what is called a ‘forward pass’ or ‘forward propagation step’ followed by a ‘backward pass’ or ‘backward propagation step’
    
    - Logistic Regression: an algorithm for binary classification
    <img width="750" alt="스크린샷 2023-06-20 오후 6 47 47" src="https://github.com/LDYWINNER/TIML/assets/79012707/99ed3cda-3184-4b8f-bcd3-e0247a1b3e2c"></img>
        - We want to output a label(y) to recognize this image as either being a cat(1) or not (0)
    <img width="277" alt="스크린샷 2023-06-20 오후 6 50 09" src="https://github.com/LDYWINNER/TIML/assets/79012707/1bcbd268-74d9-468c-9c72-456216390906"></img>
        - HOW an image is represented in a computer
            - To store an image, the computer stores 3 separate matrices corresponding to the red, green, and blue color channels of this image
            - Ex) If the image is 64x64 pixel, we have 3 64 by 64 matricies corresponding to the red, green, and blue pixel intensity values for the image
    <img width="648" alt="스크린샷 2023-06-20 오후 6 58 01" src="https://github.com/LDYWINNER/TIML/assets/79012707/6d96aff3-338a-4540-9aeb-99170797634a"></img>
        - To turn this pixel intensity values into a feature vector, we should unroll all of these pixel values into an input feature vector x
            - define a feature vector x corresponding to this image
                - a column with all the pixel intensity values from red, green, blue matrices in order
            - nx(sometimes just n) represents the dimension of the input feature vector x
    - In binary classification, our goal is to learn a classifier that can input an image represented by this feature vector x and predict whether the corresponding label y is 1 or 0

