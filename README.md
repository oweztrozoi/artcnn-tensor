# artcnn-tensor

Some of the neural networks of [ArtCNN](https://github.com/Artoriuz/ArtCNN), which double the size of a picture, as user shaders for
[mpv](https://mpv.io) that calculate on the **tensor cores** of NVIDIA RTX cards. Each is a single `.glsl` file, loaded like any other shader.
Nothing has to be installed.

> **Credits:** the networks and their weights are the work of [ArtCNN](https://github.com/Artoriuz/ArtCNN) by **João Chrisóstomo**, whose shaders
> also name **Kacper Michajłow**. If you like the pictures, that is their work. ArtCNN is under the MIT License, see [LICENSE.ArtCNN](LICENSE.ArtCNN) and the head
> of each file in `shaders`. What was written for this project (tools, tests, the passes) is under the MIT License too: [LICENSE](LICENSE).

New here is only the way the networks are calculated: with cooperative matrices (`GL_KHR_cooperative_matrix`)
instead of ordinary shader arithmetic. On the card they were tested on, a picture takes between a quarter and a little more than half of the time.

**The result is not exactly the same as that of ArtCNN's own shaders.** Both round to 16 bit floats, but at different places in the calculation. Put beside
ArtCNN's shader, in steps of 1/255:

| | three frames of an anime, 1920x1080 | artificial pictures made to be hard (noise, black and white from pixel to pixel) |
|---|---|---|
| `C4F16` | 91 to 94 % of the pixels the same, the others 1 step, hardly any 2 | 3 steps at most |
| `C4F32` | 93 to 95 % the same, the others 1 step, hardly any 2 | 3 steps at most |
| `R4F32_YCbCr` | 51 to 59 % the same, nearly all others 1 step, 3 at most | 8 % of the pixels 3 steps or more, up to 15. In a picture of slopes and thin lines up to 6 |

That does not mean that this version is the worse one: measured against the network calculated in 32 bits it is mostly the nearer of the two, see
[How exact they are](#how-exact-they-are). But if you need precisely the result of ArtCNN's shaders, use those. The `DN` and `DS` versions were not
compared in this way.

Here is what that looks like, with normal scaling on the left of every row: then ArtCNN's shader, this version, and the difference between these two 40 times as
strong (grey: none). In this part of the picture it is 1 step at most for `C4F16`, 2 for `C4F32` and 4 for `R4F32_YCbCr`, after conversion to RGB. Click on a
picture to see it in full size.

![Normal scaling, ArtCNN's own shaders, this version and the difference, on an eye in a still from When Marnie Was There](images/original-eye.png)

And the networks beside each other, all calculated by the shaders of this repository. The last picture shows what the largest of them changes against normal
scaling: the edges.

![Normal scaling and the five networks on an eye in a still from When Marnie Was There](images/networks-eye.png)

![Normal scaling and the five networks on a part with many lines of a still from Kiki's Delivery Service](images/networks-lines.png)

<sub>Stills: © 1989 Eiko Kadono/Hayao Miyazaki/Studio Ghibli, N and © 2014 Joan G. Robinson/Keiko Niwa/Studio Ghibli, NDHDMTK. Not under the licence of this
repository, see [images/README.md](images/README.md).</sub>

This project is not affiliated with ArtCNN, mpv, libplacebo or NVIDIA.

## The shaders

| file | what it does | speed against ArtCNN's own shader of the same network |
|---|---|---|
| `ArtCNN_R4F32_YCbCr_tensor.glsl`, `_DN`, `_DS` | doubles luma and chroma together | **3.8 times as fast** |
| `ArtCNN_C4F32_tensor.glsl`, `_DN`, `_DS` | doubles luma | **3.3 times as fast** |
| `ArtCNN_C4F16_tensor.glsl`, `_DN`, `_DS` | doubles luma, smaller network | **1.8 times as fast** |

`_DN` and `_DS` are ArtCNN's variants: for sources with noise and other faults, with a soft (`DN`) or a sharp result (`DS`). `R4F32_YCbCr` is one of ArtCNN's experiments.
More about the networks is to be found [there](https://github.com/Artoriuz/ArtCNN).

Measured on one NVIDIA RTX card, the original and this version on the same card one after the other, in both orders: whole pictures from 1920x1080 to
3840x2160, without a rest between them. From 1280x720 to 2560x1440 it was 3.2 times for `C4F32` and 1.8 times for `C4F16`. In mpv, with a video of 60
pictures a second, the passes of the shaders were 3.9 (`R4F32_YCbCr`), 3.7 (`C4F32`) and 1.1 to 1.4 (`C4F16`) times as fast: a card that has little to do
lowers its clock, and then there is less to gain with a small network. Other cards will give other numbers.

The programs are also compiled sooner. With an empty cache, `ArtCNN_R4F32_YCbCr` showed its first picture more than 30 times as soon as the original,
`C4F32` more than 10 times, `C4F16` twice.

### Large networks: not real time on the card they were tested on; for faster cards or stills

| file | what it does | time for a picture |
|---|---|---|
| `ArtCNN_R8F64_tensor.glsl` | doubles luma | about 4.3 times that of `ArtCNN_R4F32_YCbCr_tensor.glsl` |
| `ArtCNN_R16F96_tensor.glsl` | doubles luma; the file has 18 MB | about 25 times that of `ArtCNN_R4F32_YCbCr_tensor.glsl` |

ArtCNN offers these only as ONNX files, so there is no shader to compare them with. **Nobody has tried them on a faster card yet.** If a card cannot
keep up, mpv drops frames; for a still picture or a paused video that does not matter.

## What you need

- mpv 0.41 or newer (with libplacebo 7.360 or newer, which is what was tested), `vo=gpu-next`, `gpu-api=vulkan`
- an NVIDIA RTX card and a driver that offers `VK_KHR_cooperative_matrix` with matrices of half floats in the sizes 16x16x16 and 16x8x16, and
  subgroups of 32 threads. `vulkaninfo` lists both. `R8F64` also needs work groups of 640 threads and 48 KiB of shared memory
- free memory on the card: about 250 MB for `C4F16`, 470 MB for `C4F32`, 630 MB for `R4F32_YCbCr`, 1.2 GB for `R8F64`, 1.8 GB for
  `R16F96`. It is taken as soon as the shader is loaded, whatever the size of the video

## How to use them

Copy a file into mpv's `shaders` folder and add to `mpv.conf`:

```
vo=gpu-next
gpu-api=vulkan
glsl-shader=~~/shaders/ArtCNN_R4F32_YCbCr_tensor.glsl
```

Load one of them, not several. For `R4F32_YCbCr`, which takes colour as mpv has enlarged it to the size of luma, ArtCNN suggests `cscale=bilinear`.
The others double luma only.
The first start after a change of shader or driver takes a moment longer, because the shader is compiled; mpv keeps the result.

As in ArtCNN's own files, `C4F32` and `C4F16` (and here the large ones) only run if the picture is shown more than 1.3 times as large as it is;
`R4F32_YCbCr` always runs.

## What was changed against ArtCNN, and what was not

Not changed, in any of the files: the network (which layer reads what), the weights and the bias, apart from rounding them to 16 bits, and when a
shader runs, but for the limits to the size of the picture. The text of ArtCNN's licence is at the head of each file.

Changed, in all of the files: every pass was written anew.

- The products run on the tensor cores, 16x16 numbers at a time.
- The weights are a block of numbers at the beginning of the file, not constants in the code.
- The layers between the passes lie in one buffer, in as few places as possible.
- What the last convolution adds up is added one pass before. That is the same sum.
- If the picture is exactly the one of before (pause, or only the controls above it have moved), the network is not calculated again.
- `R8F64` multiplies in a shorter way (Winograd's F(2x2, 3x3)). `R16F96` and the smaller ones multiply directly.
- `R8F64` and `R16F96` were networks without a shader; the condition of `C4F32` was given to them.

## How exact they are

Most is calculated in 16 bit floats. The table compares the results with the same network calculated in 32 bits: PSNR of the worst channel, the
lowest of two or three kinds of video (8 and 10 bit, limited and full range), in brackets the largest error of a single pixel in steps of 1/255.
The pictures are artificial, 320x180: slopes, thin lines and flat areas on the left, on the right the hardest ones there are, black and white from pixel
to pixel, stripes and noise.

| network | slopes, lines: this one | ArtCNN's own shader | pixels, noise: this one | ArtCNN's own shader |
|---|---|---|---|---|
| `R4F32_YCbCr` | 58.7 dB (3.9) | 55.0 dB (5.1) | 50.2 dB (8.8) | 45.0 dB (12.7) |
| `C4F32` | 65.4 dB (1.0) | 59.8 dB (2.0) | 55.6 dB (2.1) | 51.5 dB (3.6) |
| `C4F32_DS` | 64.9 dB (1.1) | 59.7 dB (2.0) | 64.0 dB (1.9) | 57.5 dB (2.6) |
| `C4F16` | 67.9 dB (0.8) | 60.5 dB (1.7) | 56.0 dB (1.8) | 57.8 dB (2.3) |
| `C4F16_DN` | 68.1 dB (0.7) | 60.3 dB (1.3) | 59.1 dB (1.0) | 57.8 dB (1.4) |
| `R8F64` | 63.8 dB (1.4) | | 59.4 dB (2.6) | |
| `R16F96` | 61.7 dB (2.3) | | 52.6 dB (5.0) | |

The other files and sizes from 32x8 to 720x404, odd ones too, gave similar numbers. The largest error of all was 12 steps, in one pixel of `R4F32_YCbCr` in a
hard picture; ArtCNN's own shader has errors of that size there too.

Every shader was also given two pictures in turn, 60 times each, at two sizes, and gave bit for bit the same result every time.

## Limits

- Pictures of at least 32x8 and at most the area of 2048x1152. Smaller or larger ones pass through unchanged. For other sizes make the file anew
  with `--size`, see below. A larger one takes more memory.
- **If something is missing, the picture stays as it is without the shader.** Tested:
  - `vo=gpu` does not know such shaders. It says `Unrecognized command 'BUFFER ...'` and shows the picture without the shader.
  - `gpu-api=opengl` cannot compile them. The log says `extension KHR_cooperative_matrix not supported`, and the picture is the one without the shader.
  - Another number of threads in a subgroup, or tensor cores that calculate two small test products wrong: the shader notices, and the picture is
    only enlarged (bilinear). This was tested by building the fault into a copy of the shaders, not on such a card.
  - A card that cannot take buffers as large as these: `Custom buffer exceeds GPU limitations`, and the shader is not loaded.
  - **Not tested:** cards of AMD and Intel, and NVIDIA cards without tensor cores. What happens there is up to the driver.
- Tested on one card with one driver, on Linux, with mpv 0.41. On another card or with another driver the result could be wrong in ways the test inside the shader
  does not see. The files in `tests` tell.
- `R8F64` uses barriers between warps that do different things, which goes beyond what Vulkan promises. If it goes wrong on your card, make it with
  `--direct`: slower, but as simple as the others.

## How the files are made

`tools/make.py` writes them from ArtCNN's own files, which you download yourself. It needs Python and numpy.

```
python3 tools/make.py ArtCNN_R4F32_YCbCr.glsl
python3 tools/make.py ArtCNN_C4F32.glsl --size 3840x2160
python3 tools/make.py ArtCNN_R8F64.onnx
```

It takes the shaders of the families `C4F16`, `C4F32` and `R4F32_YCbCr` and ONNX files of the networks that double luma. The number of channels
(in steps of 16) and of blocks is read from the file. The passes themselves are the templates in `tools/templates`.

## Tests

```
cc -O2 -o tests/plrun tests/plrun.c $(pkg-config --cflags --libs libplacebo vulkan) -lm
python3 tests/check.py tests/plrun ArtCNN_C4F32.glsl shaders/ArtCNN_C4F32_tensor.glsl 192x96,333x77 8:lim,10:full --original
python3 tests/repeat.py tests/plrun 60 shaders/ArtCNN_C4F32_tensor.glsl
```

`plrun` puts a picture through shaders with libplacebo, without a window. `check.py` compares the result with the network calculated in 32 bits by
numpy, and with `--original` also that of ArtCNN's shader. `repeat.py` looks whether the same picture always gives the same result. `plrun -T`
measures times.

## Licences and credits

ArtCNN is by João Chrisóstomo; its shaders name Joao Chrisostomo and Kacper Michajłow. It is under the MIT License: see `LICENSE.ArtCNN`, and the head
of each file in `shaders`. If you like the pictures, that is their work.

What was written for this project (tools, tests, the passes) is under the MIT License too: `LICENSE`. The pictures in `images` are not: see
[there](images/README.md).
