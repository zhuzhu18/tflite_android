#include <iostream>
#include <cstdio>
#include <random>
#include <memory>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/optional_debug_tools.h"
#include "tensorflow/lite/delegates/gpu/delegate.h"
#include "tensorflow/lite/delegates/nnapi/nnapi_delegate.h"

#define CHECK(x) \
    if(!(x)) { \
        fprintf(stderr, "Error at %s:%d, ", __FILE__, __LINE__); \
        std::terminate(); \
    }

typedef struct tensor_t{
    float* ptr;
    int io_idx;
    int tensor_idx;
    std::vector<int> dims;
    TfLiteType type;
} tensor_t;

tensor_t get_tensor_by_name(const std::unique_ptr<tflite::Interpreter>& interpreter, bool is_input,
                       const char* name){
    int tensor_idx = -1; int io_idx = -1;
    int num_tensor = is_input ? interpreter->inputs().size() : interpreter->outputs().size();
    tensor_t tensor;
    for (int i = 0; i < num_tensor; ++i) {
        tensor_idx = is_input ? interpreter->inputs()[i] : interpreter->outputs()[i];
        const char* tensor_name = interpreter->tensor(tensor_idx)->name;
        if(strcmp(tensor_name, name) == 0){
            tensor.tensor_idx = tensor_idx;
            tensor.io_idx = (io_idx=i);
            break;
        }
    }
    if(tensor_idx < 0){
        fprintf(stderr, "can't find tensor: %s", name);
        exit(-1);
    }

    if(is_input){
        tensor.ptr = interpreter->typed_input_tensor<float>(io_idx);
    }
    else
        tensor.ptr = interpreter->typed_output_tensor<float>(io_idx);
    tensor.type = interpreter->tensor(tensor_idx)->type;
    auto dims = interpreter->tensor(tensor_idx)->dims;
    tensor.dims.assign(dims->data, dims->data+dims->size);
    return tensor;
}

void gen_inputs(const int size, float data[]){
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0, 1);
    for (int i = 0; i < size; ++i) {
        data[i] = dis(gen);
    }
}

TfLiteDelegate* CreateGPUDelegate(bool allow_fp16) {
    TfLiteGpuDelegateOptionsV2 gpu_opts = TfLiteGpuDelegateOptionsV2Default();
  gpu_opts.inference_preference =
      TFLITE_GPU_INFERENCE_PREFERENCE_SUSTAINED_SPEED;
  gpu_opts.inference_priority1 =
      allow_fp16 ? TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY
                : TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION;
  return TfLiteGpuDelegateV2Create(&gpu_opts);
}

int main(int argc, char** argv) {
    const char* model_path = argv[1];
    auto errorReporter = tflite::DefaultErrorReporter();
    std::unique_ptr<tflite::FlatBufferModel> model = tflite::FlatBufferModel::BuildFromFile(model_path, errorReporter);
    CHECK(model != nullptr);

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder builder {*model, resolver};
    std::unique_ptr<tflite::Interpreter> interpreter;
    CHECK(builder(&interpreter) == kTfLiteOk);

    interpreter->SetNumThreads(4);
    TfLiteDelegate* delegate = CreateGPUDelegate(true);
    CHECK(interpreter->ModifyGraphWithDelegate(delegate) == kTfLiteOk);

    // Allocate tensor buffers.
    CHECK(interpreter->AllocateTensors() == kTfLiteOk);
    printf("=== Pre-invoke Interpreter State ===\n");
//    tflite::PrintInterpreterState(interpreter.get());
    tensor_t input_tensor = get_tensor_by_name(interpreter,true,"img");    // 1x128x128x3
    tensor_t output_tensor1 = get_tensor_by_name(interpreter,false,"output_0");    // 1x896x16
//    tensor_t output_tensor2 = get_tensor_by_name(interpreter,false,"Identity_1");    // 1x896x1

    int num_elements = std::accumulate(input_tensor.dims.begin(), input_tensor.dims.end(), 1, [&](int x, int y){return x*y;});

    gen_inputs(num_elements, input_tensor.ptr);        // 生成随机的输入
    auto start = std::chrono::steady_clock::now();
    CHECK(interpreter->Invoke() == kTfLiteOk);
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    fprintf(stdout, "inference time: %fms\n", duration.count());

//    float* out1 = output_tensor1.ptr;
//    float* out2 = output_tensor2.ptr;
//    fprintf(stdout, "\n");

    return 0;
}
