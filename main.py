import cv2
import numpy as np
import matplotlib.pyplot as plt

def gaussian_mask(kernelsize, sigma):
    k = kernelsize // 2
    
    Z = np.zeros((kernelsize, kernelsize))
    for x in range(-k, k+1):
        for y in range(-k, k+1):
            numerator = -(x**2 + y**2)
            denominator = 2 * sigma**2
            Z[x+k, y+k] = (1 / (2 * np.pi * sigma**2)) * np.exp(numerator / denominator)
    
    Z = Z / Z.sum()
    return Z

def edge_mask(K):
    X = np.array(  [[-1,  0,  1],
                    [-K,  0,  K],
                    [-1,  0,  1]])

    Y = np.array(  [[-1, -K, -1],
                    [ 0,  0,  0],
                    [ 1,  K,  1]])
    
    return X, Y

def apply_mask(img, mask, masksize):
    height, width = img.shape
    k = masksize // 2
    
    output = np.zeros((height - 2*k, width - 2*k))

    for i in range(k, height - k):
        for j in range(k, width - k):
            region = img[i-k : i+k+1, j-k : j+k+1]
            output[i-k, j-k] = np.sum(region * mask)
    
    return output

def non_maximum_suppression(img, direction):
    height, width = img.shape
    output = np.zeros((height, width))
    
    direction = np.degrees(direction)
    direction[direction < 0] += 180

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            angle = direction[i, j]

            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):
                n1 = img[i, j-1]
                n2 = img[i, j+1]
            elif 22.5 <= angle < 67.5:
                n1 = img[i-1, j+1]
                n2 = img[i+1, j-1]
            elif 67.5 <= angle < 112.5:
                n1 = img[i-1, j]
                n2 = img[i+1, j]
            else:  # 112.5 to 157.5
                n1 = img[i-1, j-1]
                n2 = img[i+1, j+1]

            if img[i, j] >= n1 and img[i, j] >= n2:
                output[i, j] = img[i, j]

    return output

def hysteresis(image, low, high):
    height, width = image.shape
    output = np.zeros((height, width))

    #Binarizes the final image, values above high become 255, values between low and high become 75
    strong = 255
    weak = 75

    output[image >= high] = strong
    output[(image >= low) & (image < high)] = weak

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            if output[i, j] == weak:
                neighborhood = output[i-1:i+2, j-1:j+2]
                if np.any(neighborhood == strong):
                    output[i, j] = strong
                else:
                    output[i, j] = 0

    output[output == weak] = 0

    return output

def main():
    img = cv2.imread("images/www.jpg", cv2.IMREAD_GRAYSCALE)

    #1
    sigma = 1
    gf_kernelsize = int((6*sigma) + 1)
    gf = gaussian_mask(gf_kernelsize, sigma)
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print(gf.shape)
    #print(gf)
    out1 = apply_mask(img, gf, gf_kernelsize)

    #2
    pf_x, pf_y = edge_mask(1)
    sf_x, sf_y = edge_mask(2)

    out_px = apply_mask(out1, np.array(pf_x), 3)
    out_py = apply_mask(out1, np.array(pf_y), 3)
    out_sx = apply_mask(out1, np.array(sf_x), 3)
    out_sy = apply_mask(out1, np.array(sf_y), 3)

    gradient = np.sqrt(out_sx**2 + out_sy**2) #output of Sobel
    direction = np.arctan2(out_sy, out_sx)

    #3
    out_prewitt = np.sqrt(out_px**2 + out_py**2)

    #4
    nms = non_maximum_suppression(gradient, direction)
    out_canny = hysteresis(nms, low=50, high=150)

    fig, ax = plt.subplots(2, 2)
    ax[0][0].imshow(img, cmap='gray', vmin=0, vmax=255)
    ax[1][0].imshow(out1, cmap='gray', vmin=0, vmax=255)
    ax[0][1].imshow(gradient, cmap='gray', vmin=0, vmax=gradient.max())
    ax[1][1].imshow(out_canny, cmap='gray', vmin=0, vmax=out_canny.max())
    cv2.imwrite("output.png", out_canny)
    print(img.shape)
    print(out1.shape)
    plt.show()
        

if __name__ == "__main__":
    main()