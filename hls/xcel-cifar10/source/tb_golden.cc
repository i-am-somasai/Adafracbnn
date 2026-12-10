#include "typedefs.h"
#include "bnn.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

int main(int argc, char **argv) {
    string golden_dir = (argc > 1)
        ? argv[1]
        : "/home/somasai/Downloads/Adafracbnn/results/hls_export/golden";
    int num_images = (argc > 2) ? atoi(argv[2]) : 100;
    string out_logits_path = (argc > 3)
        ? argv[3]
        : "/home/somasai/Downloads/Adafracbnn/results/hls_csim/logits.bin";

    string input_path = golden_dir + "/conv1_input.bin";
    string labels_path = golden_dir + "/labels.bin";

    ifstream ifs_in(input_path.c_str(), ios::in | ios::binary);
    if (!ifs_in) {
        cerr << "ERROR: Cannot open " << input_path << endl;
        return 1;
    }
    size_t img_bytes = static_cast<size_t>(num_images) * 96 * 32 * 32;
    vector<unsigned char> images(img_bytes);
    ifs_in.read(reinterpret_cast<char *>(images.data()), img_bytes);
    if (!ifs_in) {
        cerr << "ERROR: Failed reading " << img_bytes << " bytes from " << input_path << endl;
        return 1;
    }
    ifs_in.close();

    ifstream ifs_lbl(labels_path.c_str(), ios::in | ios::binary);
    if (!ifs_lbl) {
        cerr << "ERROR: Cannot open " << labels_path << endl;
        return 1;
    }
    vector<unsigned char> labels(num_images);
    ifs_lbl.read(reinterpret_cast<char *>(labels.data()), num_images);
    if (!ifs_lbl) {
        cerr << "ERROR: Failed reading labels from " << labels_path << endl;
        return 1;
    }
    ifs_lbl.close();

    vector<float> all_logits(static_cast<size_t>(num_images) * 10, 0.0f);
    int correct = 0;

    for (int k = 0; k < num_images; k++) {
        uint64 image_hw[3][32][32];
        size_t base = static_cast<size_t>(k) * 96 * 32 * 32;
        for (int j = 0; j < 3; j++) {
            for (int row = 0; row < 32; row++) {
                for (int col = 0; col < 32; col++) {
                    uint64 word = 0;
                    for (int b = 0; b < 32; b++) {
                        size_t idx = base + static_cast<size_t>(j * 32 + b) * 32 * 32 +
                                     static_cast<size_t>(row) * 32 + col;
                        if (images[idx] > 0) {
                            word[63 - b] = 1;
                        }
                    }
                    image_hw[j][row][col] = word;
                }
            }
        }

        float output[10];
        FracNet_T(image_hw, output);

        int pred = 0;
        float best = output[0];
        for (int c = 0; c < 10; c++) {
            all_logits[static_cast<size_t>(k) * 10 + c] = output[c];
            if (output[c] > best) {
                best = output[c];
                pred = c;
            }
        }
        if (pred == static_cast<int>(labels[k])) {
            correct++;
        }
    }

    ofstream ofs_out(out_logits_path.c_str(), ios::out | ios::binary);
    if (!ofs_out) {
        cerr << "ERROR: Cannot open output " << out_logits_path << endl;
        return 1;
    }
    ofs_out.write(
        reinterpret_cast<const char *>(all_logits.data()),
        static_cast<size_t>(num_images) * 10 * sizeof(float)
    );
    ofs_out.close();

    cout << "TB_GOLDEN_SUMMARY num_images=" << num_images
         << " correct=" << correct
         << " acc=" << (100.0 * correct / num_images) << "%" << endl;
    return 0;
}
