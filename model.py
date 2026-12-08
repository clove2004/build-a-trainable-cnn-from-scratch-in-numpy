"""
Build a Trainable CNN from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - argmax_rows
def argmax_rows(matrix):
    # TODO: return the index of the largest element in each row of a 2D array
    return np.argmax(matrix, axis=1)

# Step 2 - row_max
import numpy as np

def row_max(matrix):
    # TODO: return the maximum value of each row of `matrix` with keepdims True for broadcasting.
    return np.max(matrix, axis=1, keepdims=True)

# Step 3 - row_sum
import numpy as np

def row_sum(matrix):
    """Return per-row sums of a 2D array with shape (N, 1)."""
    # TODO: return the sum along axis 1 keeping the reduced dimension
    return np.sum(matrix, axis=1, keepdims=True)

# Step 4 - exp_shifted
import numpy as np

def exp_shifted(logits):
    """Subtract per-row max from logits and exponentiate elementwise."""
    # TODO: shift each row of logits by its max and return elementwise exp
    return np.exp(logits - row_max(logits))

# Step 5 - stable_softmax
def stable_softmax(logits):
    # TODO: Compute a numerically stable softmax row-wise over (N, C) logits.
    ex = exp_shifted(logits)
    rm = row_sum(ex)
    return ex/rm

# Step 6 - one_hot
def one_hot(labels, num_classes):
    # TODO: convert integer labels into a (N, num_classes) one-hot float matrix
    N = len(labels)
    ans = np.zeros((N, num_classes), dtype=float)
    for i in range (N):
        ans[i][labels[i]] = 1.0
    return ans

# Step 7 - gather_true_class_probs
def gather_true_class_probs(probs, labels):
    # TODO: return probs[i, labels[i]] for every row i as a 1D length-N array.
    N = len(probs)
    ans = np.zeros(N, dtype=float)
    for i in range (N):
        ans[i] = probs[i][labels[i]]
    return ans

# Step 8 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, labels, eps=1e-12):
    # TODO: return the mean negative log-likelihood of the true-class probabilities
    probs_true = gather_true_class_probs(probs, labels)
    probs_clip = np.clip(probs_true, eps, 1.0)
    return -np.mean(np.log(probs_clip))

# Step 9 - accuracy
def accuracy(logits_or_probs, labels):
    # TODO: return the fraction of rows whose argmax matches the integer label.
    preds = argmax_rows(logits_or_probs)
    return np.mean(preds == labels)

# Step 10 - he_std
def he_std(fan_in):
    # TODO: return the He initialization standard deviation sqrt(2 / fan_in).
    return np.sqrt(2/fan_in)

# Step 11 - he_init
def he_init(shape, fan_in, seed):
    # TODO: sample a weight tensor from a normal distribution scaled by He std using the seed.
    np.random.seed(seed)
    std = he_std(fan_in)
    return np.random.normal(loc=0.0, scale=std, size=shape)

# Step 12 - init_zero_bias
import numpy as np

def init_zero_bias(length):
    # TODO: return a 1D float array of zeros with the given length.
    return np.zeros(length, dtype=float)

# Step 13 - pad_2d
def pad_2d(images, pad):
    # TODO: zero-pad the spatial (H, W) dims of a 4D (N, C, H, W) tensor by `pad` on each side.
    pad_width = ((0, 0), (0, 0), (pad, pad), (pad, pad))
    return np.pad(images, pad_width=pad_width, mode="constant", constant_values = 0)

# Step 14 - output_spatial_size
def output_spatial_size(input_size, kernel, stride, padding):
    # TODO: return the conv/pool output spatial dimension from input_size, kernel, stride, padding
    return ((input_size + 2*padding - kernel)//stride) + 1

# Step 15 - im2col
def im2col(images, kernel_h, kernel_w, stride, padding):
    # TODO: Unroll overlapping patches of a 4D image tensor into a 2D column matrix.
    N, C, H, W = images.shape
    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)
    imcur = pad_2d(images, padding)

    patch_dim = C * kernel_h * kernel_w
    if out_h <= 0 or out_w <= 0:
        return np.empty((0, patch_dim), dtype=images.dtype)

    patches = []
    for i in range(out_h):
        for j in range(out_w):
            h_start, w_start = i * stride, j * stride
            patch = imcur[
                :, :, h_start : h_start + kernel_h, w_start : w_start + kernel_w
            ]
            patch = patch.reshape(N, patch_dim)  # (N, C * kernel_h * kernel_w)
            patches.append(patch)
    # Stack theo axis=1 -> (N, out_h * out_w, patch_dim), rồi reshape -> (N * out_h * out_w, patch_dim)
    ans = np.stack(patches, axis=1).reshape(N * out_h * out_w, patch_dim)
    return ans

# Step 16 - col2im
def col2im(cols, input_shape, kernel_h, kernel_w, stride, padding):
    # TODO: re-roll a (N*out_h*out_w, C*kh*kw) column matrix back into a (N, C, H, W) tensor
    N, C, H, W = input_shape
    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)

    H_pad = H + 2 * padding
    W_pad = W + 2 * padding
    padded = np.zeros((N, C, H_pad, W_pad), dtype=cols.dtype)

    if out_h <= 0 or out_w <= 0:
        return (
            padded[:, :, padding : padding + H, padding : padding + W]
            if padding > 0
            else padded
        )

    # Khôi phục cấu trúc: (N, out_h, out_w, C, kernel_h, kernel_w)
    cols_reshaped = cols.reshape(N, out_h, out_w, C, kernel_h, kernel_w)

    for i in range(out_h):
        for j in range(out_w):
            h_start, w_start = i * stride, j * stride
            padded[:, :, h_start : h_start + kernel_h, w_start : w_start + kernel_w] += cols_reshaped[
                :, i, j, :, :, :
            ]

    if padding > 0:
        return padded[:, :, padding : padding + H, padding : padding + W]
    return padded

# Step 17 - conv2d_forward
def conv2d_forward(x, weights, bias, stride, padding):
    # TODO: convolve x with weights using im2col, add bias, return output and a backprop cache.
    C_out, C_in, kernel_h, kernel_w = weights.shape
    N, _, H, W = x.shape
    cols = im2col(x, kernel_h, kernel_w, stride, padding) # (N * out_h * out_w, C_in * kernel_h * kernel_w)

    out_h = output_spatial_size(H, kernel_h, stride, padding)
    out_w = output_spatial_size(W, kernel_w, stride, padding)
    W_col = weights.reshape(C_out, -1).T # (C_in * kernel_h * kernel_w, C_out)

    outputs = cols @ W_col + bias # (N * out_h * out_w, C_out)
    outputs = (outputs.reshape(N, out_h, out_w, C_out)).transpose(0,3,1,2) # (N, C_out, out_h, out_w)
    
    return outputs, {
        'x_shape': x.shape,
        'weights': weights,
        'cols': cols,
        'stride': stride,
        'padding': padding,
        'kernel_h': kernel_h,
        'kernel_w': kernel_w
    }

# Step 18 - conv2d_grad_input
def conv2d_grad_input(d_out, cache):
    # TODO: backprop d_out through the conv input using col2im
    C_out, C_in, kernel_h, kernel_w = cache['weights'].shape
    W = cache['weights'].reshape(C_out, -1) # (C_out, C_in * kernel_h * kernel_w)
    d = d_out.transpose(0, 2, 3, 1).reshape(-1, C_out) # (N * out_h * out_w, C_out)
    return col2im(d @ W, cache['x_shape'],kernel_h, kernel_w, cache['stride'], cache['padding'])

# Step 19 - conv2d_grad_weights
def conv2d_grad_weights(d_out, cache):
    # TODO: return dL/dW shaped (C_out, C_in, kH, kW) from d_out and the im2col cache.

    # d_out shape (N, C_out, out_h, out_w)
    C_out, C_in, kernel_h, kernel_w = cache['weights'].shape
    d = d_out.transpose(1, 0, 2, 3).reshape(C_out, -1) # (C_out, N * out_h * out_w)
    dw = d @ cache['cols'] # (C_out, C_in * kernel_h * kernel_w)
    dw = dw.reshape(C_out, C_in * kernel_h, kernel_w).reshape(C_out, C_in, kernel_h, kernel_w)
    return dw

# Step 20 - conv2d_grad_bias
def conv2d_grad_bias(d_out):
    # TODO: return a length C_out gradient by reducing d_out over batch and spatial axes
    return np.sum(d_out, axis=(0, 2, 3))

# Step 21 - conv2d_backward
def conv2d_backward(d_out, cache):
    # TODO: return (dx, dW, db) using the conv2d gradient helpers and the forward cache
    dx, dW, db = conv2d_grad_input(d_out, cache), conv2d_grad_weights(d_out, cache), conv2d_grad_bias(d_out)
    return dx, dW, db

# Step 22 - maxpool2d_forward
def maxpool2d_forward(x, kernel, stride):
    # TODO: run 2D max pooling and cache the in-window argmax of each output cell.
    N, C, H, W = x.shape
    out_h = output_spatial_size(H, kernel, stride, 0)
    out_w = output_spatial_size(W, kernel, stride, 0)
    outputans = np.zeros((N, C, out_h, out_w), dtype=x.dtype)
    argmax = np.zeros((N, C, out_h, out_w), dtype=np.int64)
    for i in range (N):
        for j in range (C):
            for k in range (out_h):
                for l in range (out_w):
                    start_h = stride * k
                    start_w = stride * l 
                    end_h = min(start_h + kernel, H)
                    end_w = min(start_w + kernel, W)
                    window = x[
                        i, j, start_h : end_h, start_w : end_w
                    ]
                    flat_window = window.reshape(-1)
                    idx = int(np.argmax(flat_window))
                    outputans[i, j, k, l] = flat_window[idx]
                    argmax[i, j, k, l] = idx
    cache = {
        "x_shape": x.shape,
        "argmax": argmax,
        "kernel": kernel,
        "stride": stride,
    }
    return outputans, cache

# Step 23 - scatter_grad_window
import numpy as np

def scatter_grad_window(grad_value, argmax_index, kernel):
    # TODO: place grad_value at the argmax position within a (kernel, kernel) zero array.
    ans = np.zeros((kernel, kernel), dtype=float)
    ans[argmax_index//kernel, argmax_index%kernel] = grad_value
    return ans

# Step 24 - maxpool2d_backward
def maxpool2d_backward(d_out, cache):
    # TODO: scatter each d_out value to the cached argmax position in its window
    N, C, out_h, out_w = d_out.shape
    _, _, h, w = cache["x_shape"]
    dx = np.zeros((N, C, h, w), dtype=float)
    for i in range (N):
        for j in range(C):
            for k in range (out_h):
                for l in range (out_w):
                    start_h = cache["stride"] * k
                    start_w = cache["stride"] * l 
                    end_h = min(start_h + cache["kernel"], h)
                    end_w = min(start_w + cache["kernel"], w)
                    dx[i, j, start_h:end_h, start_w:end_w] += scatter_grad_window(
                        d_out[i, j, k, l], 
                        cache["argmax"][i, j, k, l],
                        cache["kernel"]
                    ) 
    return dx

# Step 25 - relu_forward
def relu_forward(x):
    # TODO: Compute the elementwise ReLU and cache the input for backprop.
    return np.maximum(x, 0.0), {'x': x}

# Step 26 - relu_backward
def relu_backward(d_out, cache):
    # TODO: mask the upstream gradient by the positive entries of the cached input.
    return np.where(cache['x'] > 0, 1.0, 0.0) * d_out

# Step 27 - flatten_forward
def flatten_forward(x):
    # TODO: reshape a 4D feature map into a 2D batch matrix and cache the original shape
    N, C, H, W = x.shape
    x_re = x.reshape(N, -1)
    return x_re, {'x_shape': x.shape}

# Step 28 - flatten_backward
import numpy as np

def flatten_backward(d_out, cache):
    # TODO: reshape the upstream gradient back to the original 4D feature map shape.
    N, C, H, W = cache['x_shape']
    return d_out.reshape(N, C, H, W)

# Step 29 - linear_forward
def linear_forward(x, weights, bias):
    # TODO: compute X @ W + b and cache the inputs needed for backprop.
    return x @ weights + bias, {'x': x, 'weights': weights}

# Step 30 - linear_grad_input
import numpy as np

def linear_grad_input(d_out, cache):
    """Gradient of a linear layer w.r.t. its input X."""
    # TODO: return dL/dX given d_out (N, D_out) and cache['weights'] (D_in, D_out)
    return d_out @ cache['weights'].T

# Step 31 - linear_grad_weights
import numpy as np

def linear_grad_weights(x, dout):
    """Gradient of loss wrt linear-layer weights W of shape (D_in, D_out)."""
    # TODO: Compute the gradient of a linear layer's loss wrt its weight matrix W.
    return x.T @ dout

# Step 32 - linear_grad_bias
import numpy as np

def linear_grad_bias(dout):
    # TODO: Compute the bias gradient of a linear layer given upstream gradient dout.
    return np.sum(dout, axis=0)

# Step 33 - linear_backward
def linear_backward(dout, cache):
    # TODO: combine input, weight, and bias gradients for a linear layer using the cache
    dx, dW, db = linear_grad_input(dout, cache), linear_grad_weights(cache['x'], dout), linear_grad_bias(dout)
    return dx, dW, db

# Step 34 - softmax_cross_entropy_forward
def softmax_cross_entropy_forward(logits, y):
    # TODO: return the mean cross-entropy loss for logits (N, C) and integer labels y (N,).
    probs = stable_softmax(logits)
    loss = float(cross_entropy_loss(probs, y))
    return 0.0 if loss == 0.0 else max(0.0, loss)

# Step 35 - softmax_cross_entropy_backward
def softmax_cross_entropy_backward(logits, y):
    # TODO: return the fused softmax-cross-entropy gradient of shape (N, C).
    N, C = logits.shape
    y_one_hot = one_hot(y, C)
    probs = stable_softmax(logits)
    return (1/N)*(probs - y_one_hot)

# Step 36 - sgd_step
import numpy as np

def sgd_step(param, grad, lr):
    # TODO: return the SGD-updated parameter array (param - lr * grad).
    return param - lr*grad

# Step 37 - adam_update_m
import numpy as np

def adam_update_m(m, grad, beta_one):
    # TODO: return the updated first moment estimate using beta_one and grad.
    return beta_one*m + (1-beta_one)*grad

# Step 38 - adam_update_v
import numpy as np

def adam_update_v(v, grad, beta_two):
    # TODO: return the updated Adam second moment estimate as an EMA of squared gradients.
    return beta_two*v + (1 - beta_two)*(grad**2)

# Step 39 - adam_bias_correct
def adam_bias_correct(moment, beta, t):
    # TODO: return moment divided by (1 - beta**t) to undo Adam's zero-init bias.
    return moment/(1 - beta**t)

# Step 40 - adam_param_step
import numpy as np

def adam_param_step(param, m_hat, v_hat, lr, eps):
    # TODO: apply one Adam parameter update using bias-corrected moments
    return param - lr * m_hat/(np.sqrt(v_hat) + eps)

# Step 41 - adam_step
import numpy as np

def adam_step(param, grad, m, v, t, lr, beta_one, beta_two, eps):
    # TODO: chain the four Adam helpers and return (new_param, new_m, new_v)
    m_new = adam_update_m(m, grad, beta_one)
    v_new = adam_update_v(v, grad, beta_two)
    m_hat = adam_bias_correct(m_new, beta_one, t)
    v_hat = adam_bias_correct(v_new, beta_two, t)
    param_new = adam_param_step(param, m_hat, v_hat, lr, eps)
    return param_new, m_new, v_new

# Step 42 - init_conv_layer
def init_conv_layer(out_channels, in_channels, kernel_size, seed=0):
    # TODO: Build He-initialized weights and a zero bias for a single conv layer.
    W = he_init((out_channels, in_channels, kernel_size, kernel_size), in_channels * kernel_size * kernel_size, seed)
    b = init_zero_bias(out_channels)
    return {'W': W, 'b': b}

# Step 43 - init_linear_layer
def init_linear_layer(in_features, out_features, seed=0):
    # TODO: return {'W': He-init matrix (in_features, out_features), 'b': zero bias (out_features,)}
    W = he_init((in_features, out_features), in_features, seed)
    b = init_zero_bias(out_features)
    return {'W': W, 'b': b}

# Step 44 - init_lenet
def init_lenet(in_channels, num_classes, seed=0):
    # TODO: build conv1, conv2, fc1, fc2 with the right shapes and return them in a dict.
    conv1 = init_conv_layer(6, in_channels, 5, seed)
    conv2 = init_conv_layer(16, 6, 5, seed)
    fc1 = init_linear_layer(16*4*4, 120, seed)
    fc2 = init_linear_layer(120, num_classes, seed)
    return {
        'conv1': conv1,
        'conv2': conv2,
        'fc1': fc1,
        'fc2': fc2
    }

# Step 45 - forward_conv_block
def forward_conv_block(x, W, b, pool_size, stride, pad):
    # TODO: run conv2d -> relu -> maxpool2d and return (out, cache_dict)
    y, conv_cache = conv2d_forward(x, W, b, stride, pad)
    y_re, relu_cache = relu_forward(y)
    outputs, pool_cache = maxpool2d_forward(y_re, pool_size, pool_size)
    return outputs, {'conv_cache': conv_cache, 'relu_cache': relu_cache, 'pool_cache': pool_cache}

# Step 46 - forward_classifier_block
def forward_classifier_block(x, fc1, fc2):
    # TODO: run flatten -> linear -> relu -> linear and return logits plus a cache dict.
    x_flatten, flatten_cache = flatten_forward(x)
    y, fc1_cache = linear_forward(x_flatten, fc1['W'], fc1['b'])
    y_relu, relu_cache = relu_forward(y)
    outputs, fc2_cache = linear_forward(y_relu, fc2['W'], fc2['b'])
    return outputs, {
        'flatten_cache': flatten_cache,
        'fc1_cache': fc1_cache,
        'relu_cache': relu_cache,
        'fc2_cache': fc2_cache
    }

# Step 47 - lenet_forward
def lenet_forward(x, params):
    # TODO: run two conv blocks then the classifier block and return (logits, caches).
    out1, cache1 = forward_conv_block(
        x, params['conv1']['W'], params['conv1']['b'], pool_size=2, stride=1, pad=0
    )
    out2, cache2 = forward_conv_block(
        out1, params['conv2']['W'], params['conv2']['b'], pool_size=2, stride=1, pad=0
    )
    out3, cache3 = forward_classifier_block(out2, params['fc1'], params['fc2'])
    return out3, {
        'block1': cache1,
        'block2': cache2,
        'classifier': cache3
    }

# Step 48 - backward_conv_block
def backward_conv_block(dout, cache):
    # TODO: backprop dout through the cached pool, relu, and conv layers in reverse order.
    pool_cache = cache['pool_cache']
    d_out_pool = maxpool2d_backward(dout, pool_cache) 
    
    relu_cache = cache['relu_cache']
    d_out_relu = relu_backward(d_out_pool, relu_cache)

    conv_cache = cache['conv_cache']
    dx, dW, db = conv2d_backward(d_out_relu, conv_cache)
    return dx, dW, db

# Step 49 - backward_classifier_block
def backward_classifier_block(dlogits, cache):
    # TODO: backprop through fc2 -> relu -> fc1 -> flatten using the cached values

    fc2_cache = cache['fc2_cache']
    d_x2, dW2, db2 = linear_backward(dlogits, fc2_cache)

    relu_cache = cache['relu_cache']
    d_relu = relu_backward(d_x2, relu_cache)

    fc1_cache = cache['fc1_cache']
    d_x1, dW1, db1 = linear_backward(d_relu, fc1_cache)

    flatten_cache = cache['flatten_cache']
    d_flatten = flatten_backward(d_x1, flatten_cache)

    return {
        'dx': d_flatten,
        'fc1': {'dW': dW1, 'db': db1},
        'fc2': {'dW': dW2, 'db': db2}
    }

# Step 50 - lenet_backward
def lenet_backward(dlogits, caches):
    # TODO: walk classifier and conv block caches in reverse to assemble all gradients
    cache_classifier = caches['classifier']
    dic = backward_classifier_block(dlogits, cache_classifier)
    dx, fc1, fc2 = dic['dx'], dic['fc1'], dic['fc2']

    class_block2 = caches['block2']
    dx_block2, dWconv2, dbconv2 = backward_conv_block(dx, class_block2)

    class_block1 = caches['block1']
    dx_block1, dWconv1, dbconv1 = backward_conv_block(dx_block2, class_block1)

    return {
        'conv1': {'dW': dWconv1, 'db': dbconv1},
        'conv2': {'dW': dWconv2, 'db': dbconv2},
        'fc1': fc1,
        'fc2': fc2
    }

# Step 51 - lenet_predict
def lenet_predict(x, params):
    # TODO: Return the argmax class index per sample from a LeNet forward pass.
    out, _ = lenet_forward(x, params)
    return argmax_rows(out)

# Step 52 - build_synthetic_image_dataset
def build_synthetic_image_dataset(num_samples, num_classes, image_size, in_channels=1, seed=0):
    # TODO: Return (x, y) for a reproducible synthetic NCHW image dataset.
    rng = np.random.default_rng(seed)
    y = rng.integers(0, num_classes, size=(num_samples,))
    x = rng.standard_normal(size=(num_samples, in_channels, image_size, image_size), dtype=np.float64)
    for k in range(num_classes):
        x[y == k] += k - (num_classes - 1) / 2
    return x, y

# Step 53 - shuffle_indices
import numpy as np

def shuffle_indices(n, seed=0):
    # TODO: return a reproducible permutation of [0, n) as an int ndarray of shape (n,).
    np.random.seed(seed)
    return np.random.permutation(n)

# Step 54 - train_test_split
def train_test_split(x, y, test_fraction=0.2, seed=0):
    # TODO: partition x and y into train and test halves using a shared shuffled order.
    n = len(y)
    per = shuffle_indices(n, seed)
    n_test = int(n*test_fraction)
    x_test, y_test = x[per[:n_test]], y[per[:n_test]]
    x_train, y_train = x[per[n_test:]], y[per[n_test:]]
    return x_train, y_train, x_test, y_test

# Step 55 - iterate_minibatches
def iterate_minibatches(x, y, batch_size, seed=0):
    # TODO: yield shuffled mini-batches of features and labels for one epoch of training.
    n_samples = x.shape[0]
    indices = shuffle_indices(n_samples, seed=seed)
    for start in range(0, n_samples - batch_size + 1, batch_size):
        batch_idx = indices[start:start + batch_size]
        yield x[batch_idx], y[batch_idx]

# Step 56 - train_step
def train_step(params, opt_state, xb, yb, lr, beta_one, beta_two, eps, step):
    # TODO: Run forward + loss + backward and apply one Adam update to every parameter.
    logits, caches = lenet_forward(xb, params)
    loss_forward = softmax_cross_entropy_forward(logits, yb)
    d_logits = softmax_cross_entropy_backward(logits, yb)
    grads = lenet_backward(d_logits, caches)

    new_params = {
        'conv1': {'W': None, 'b': None},
        'conv2': {'W': None, 'b': None},
        'fc1': {'W': None, 'b': None},
        'fc2': {'W': None, 'b': None}
    }
    new_opt = {
        'conv1': {'W': {'m': None, 'v': None}, 'b': {'m': None, 'v': None}},
        'conv2': {'W': {'m': None, 'v': None}, 'b': {'m': None, 'v': None}},
        'fc1': {'W': {'m': None, 'v': None}, 'b': {'m': None, 'v': None}},
        'fc2': {'W': {'m': None, 'v': None}, 'b': {'m': None, 'v': None}}
    }
    for key1, val in params.items():
        for key2 in val.keys():
            new_params[key1][key2], new_opt[key1][key2]['m'], new_opt[key1][key2]['v']= adam_step(
                params[key1][key2], 
                grads[key1]['d' + key2],
                opt_state[key1][key2]['m'],
                opt_state[key1][key2]['v'],
                step,
                lr,
                beta_one,
                beta_two,
                eps
            )
    return new_params, new_opt, loss_forward

# Step 57 - train_one_epoch
def train_one_epoch(params, opt_state, x, y, batch_size, lr, beta_one, beta_two, eps, step_counter, seed=0):
    # TODO: iterate minibatches and apply one train_step per batch, tracking losses and step_counter.
    losses = []
    for xb, yb in iterate_minibatches(x, y, batch_size, seed):
        step_counter += 1
        params, opt_state, loss = train_step(params, opt_state, xb, yb, lr, beta_one, beta_two, eps, step_counter)
        losses.append(loss)
    return params, opt_state, step_counter, losses

# Step 58 - train_loop
def train_loop(params, x_train, y_train, num_epochs, batch_size, lr=1e-3, beta_one=0.9, beta_two=0.999, eps=1e-8, seed=0):
    # TODO: initialize Adam state, loop epochs calling train_one_epoch, return (params, loss_history).
    opt_state = {
        layer_name: {
            param_name: {
                'm': np.zeros_like(param_val),
                'v': np.zeros_like(param_val),
            }
            for param_name, param_val in layer_params.items()
        }
        for layer_name, layer_params in params.items()
    }
    step_counter = 0
    loss_history = []
    for epoch in range (num_epochs):
        params, opt_state, step_counter, losses = train_one_epoch(
            params, opt_state, x_train, y_train, batch_size, lr, beta_one, beta_two, eps, step_counter, seed + epoch
        )
        loss_history.extend(losses)
    return params, loss_history

# Step 59 - evaluate
def evaluate(params, x, y):
    # TODO: return the fraction of samples whose predicted class equals the label.
    y_pred = lenet_predict(x, params)
    return np.mean(y_pred == y)

