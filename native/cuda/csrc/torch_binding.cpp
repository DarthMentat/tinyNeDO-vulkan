// PyTorch C++/CUDA Custom Op & Zero-Copy Solver Binding for Tiny-NeDO v2
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include "tiny_nedo_cuda.h"

#include <cmath>
#include <vector>

class PyTinyNedoCudaSolver {
public:
    PyTinyNedoCudaSolver(
        torch::Tensor weights_f16,
        torch::Tensor positions,
        torch::Tensor pinned,
        torch::Tensor faces,
        torch::Tensor face_dm,
        torch::Tensor face_area,
        torch::Tensor hinges,
        torch::Tensor hinge_w,
        torch::Tensor csr_row,
        torch::Tensor csr_nbr,
        torch::Tensor cluster_id,
        torch::Tensor cluster_inv,
        torch::Tensor coarse_row,
        torch::Tensor coarse_nbr
    ) : w_(weights_f16.contiguous()),
        pos_(positions.contiguous().clone()),
        faces_(faces.contiguous()),
        face_dm_(face_dm.contiguous()),
        face_area_(face_area.contiguous()),
        hinges_(hinges.contiguous()),
        hinge_w_(hinge_w.contiguous()),
        csr_row_(csr_row.contiguous()),
        csr_nbr_(csr_nbr.contiguous()),
        cid_(cluster_id.contiguous()),
        cinv_(cluster_inv.contiguous()),
        crow_(coarse_row.contiguous()),
        cnbr_(coarse_nbr.contiguous())
    {
        TORCH_CHECK(w_.is_cuda() && w_.dtype() == torch::kFloat16 && w_.numel() == 11272,
                    "weights_f16 must be CUDA float16[11272]");
        auto dev = pos_.device();
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(dev);

        int64_t N = pos_.size(0);
        int64_t C = cinv_.size(0);
        int64_t rp = (N + 63) / 64;

        vel_ = torch::zeros({N, 4}, fopt);
        vel_.select(1, 3).copy_(pinned.to(dev, torch::kFloat32));
        inertial_ = pos_.clone();
        candidate_ = pos_.clone();
        pred_disp_ = torch::zeros({N, 4}, fopt);
        grad_ = torch::zeros({N, 4}, fopt);
        raw_grad_ = torch::zeros({N, 4}, fopt);
        last_grad_ = torch::zeros({N, 4}, fopt);
        last_update_ = torch::zeros({N, 4}, fopt);
        float init_ls = std::log(1.0e-4f);
        log_scale_ = torch::full({2, 4}, init_ls, fopt);
        update_out_ = torch::zeros({N, 4}, fopt);
        pin_targets_ = torch::zeros({N, 4}, fopt);

        reduce_stats_ = torch::zeros({rp, 4}, fopt);
        h0_ = torch::zeros({N, 32}, fopt);
        v_ = torch::zeros({N, 32}, fopt);
        dir_ = torch::zeros({N, 4}, fopt);
        pool_acc_ = torch::zeros({32}, iopt);
        coarse_acc_ = torch::zeros({C, 32}, iopt);
        coarse_h_ = torch::zeros({C, 32}, fopt);
        coarse_out_ = torch::zeros({C, 32}, fopt);

        buf_.num_verts = uint32_t(N);
        buf_.num_faces = uint32_t(faces_.size(0));
        buf_.num_hinges = uint32_t(hinges_.size(0));
        buf_.num_tets = 0;
        buf_.num_clusters = uint32_t(C);
        buf_.reduce_parts = uint32_t(rp);

        buf_.d_weights_f16 = w_.data_ptr();
        buf_.d_faces = reinterpret_cast<uint32_t*>(faces_.data_ptr());
        buf_.d_face_dm = face_dm_.data_ptr<float>();
        buf_.d_face_area = face_area_.data_ptr<float>();
        buf_.d_hinges = reinterpret_cast<uint32_t*>(hinges_.data_ptr());
        buf_.d_hinge_w = hinge_w_.data_ptr<float>();
        buf_.d_csr_row = reinterpret_cast<uint32_t*>(csr_row_.data_ptr());
        buf_.d_csr_nbr = reinterpret_cast<uint32_t*>(csr_nbr_.data_ptr());
        buf_.d_cluster_id = reinterpret_cast<uint32_t*>(cid_.data_ptr());
        buf_.d_cluster_inv = cinv_.data_ptr<float>();
        buf_.d_coarse_row = reinterpret_cast<uint32_t*>(crow_.data_ptr());
        buf_.d_coarse_nbr = reinterpret_cast<uint32_t*>(cnbr_.data_ptr());

        buf_.d_pos_curr = pos_.data_ptr<float>();
        buf_.d_vel_curr = vel_.data_ptr<float>();
        buf_.d_inertial = inertial_.data_ptr<float>();
        buf_.d_candidate = candidate_.data_ptr<float>();
        buf_.d_pred_disp = pred_disp_.data_ptr<float>();
        buf_.d_grad = grad_.data_ptr<float>();
        buf_.d_raw_grad = raw_grad_.data_ptr<float>();
        buf_.d_last_grad = last_grad_.data_ptr<float>();
        buf_.d_last_update = last_update_.data_ptr<float>();
        buf_.d_log_scale = log_scale_.data_ptr<float>();
        buf_.d_update_out = update_out_.data_ptr<float>();
        buf_.d_pin_targets = pin_targets_.data_ptr<float>();

        buf_.d_reduce_stats = reduce_stats_.data_ptr<float>();
        buf_.d_h0 = h0_.data_ptr<float>();
        buf_.d_v = v_.data_ptr<float>();
        buf_.d_dir = dir_.data_ptr<float>();
        buf_.d_pool_acc = pool_acc_.data_ptr<int32_t>();
        buf_.d_coarse_acc = coarse_acc_.data_ptr<int32_t>();
        buf_.d_coarse_h = coarse_h_.data_ptr<float>();
        buf_.d_coarse_out = coarse_out_.data_ptr<float>();
    }

    ~PyTinyNedoCudaSolver() {
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    }

    std::tuple<torch::Tensor, torch::Tensor> forward_only(
        torch::Tensor grad, torch::Tensor last_grad, torch::Tensor last_update,
        torch::Tensor log_scale, bool use_wmma
    ) {
        grad_.copy_(grad);
        last_grad_.copy_(last_grad);
        last_update_.copy_(last_update);
        log_scale_[0].narrow(0, 0, 3).copy_(log_scale);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        tinynedo_cuda_forward_launch(buf_, use_wmma ? 1 : 0, stream);
        return {update_out_.clone(), log_scale_[1].narrow(0, 0, 3).clone()};
    }

    void step(int substeps, int iterations, float dt, bool use_wmma, bool use_graph) {
        TinyNedoCudaStepParams p{};
        p.substeps = uint32_t(substeps);
        p.iterations = uint32_t(iterations);
        p.dt = dt;
        p.warp_scale = 1.5f;
        p.weft_scale = 1.0f;
        p.wind[0] = 2.0f; p.wind[2] = -3.0f; p.wind_drag = 0.2f; p.wind_lift = 0.1f;
        p.sphere_pos[1] = 0.5f; p.sphere_pos[2] = -0.15f; p.sphere_pos[3] = 0.18f;
        p.use_wmma = use_wmma ? 1 : 0;
        p.use_cuda_graph = use_graph ? 1 : 0;

        auto stream = at::cuda::getCurrentCUDAStream().stream();
        if (!use_graph) {
            tinynedo_cuda_step_launch(buf_, p, stream);
            return;
        }
        if (!graph_exec_ || cached_sub_ != substeps || cached_iter_ != iterations || cached_wmma_ != use_wmma) {
            if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
            cudaStream_t cap_stream;
            cudaStreamCreate(&cap_stream);
            cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
            tinynedo_cuda_step_launch(buf_, p, cap_stream);
            cudaGraph_t graph = nullptr;
            cudaStreamEndCapture(cap_stream, &graph);
            cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_stream);
            cached_sub_ = substeps; cached_iter_ = iterations; cached_wmma_ = use_wmma;
        }
        cudaGraphLaunch(graph_exec_, stream);
    }

    torch::Tensor positions() const { return pos_; }

private:
    torch::Tensor w_, pos_, faces_, face_dm_, face_area_, hinges_, hinge_w_;
    torch::Tensor csr_row_, csr_nbr_, cid_, cinv_, crow_, cnbr_;
    torch::Tensor vel_, inertial_, candidate_, pred_disp_, grad_, raw_grad_, last_grad_, last_update_;
    torch::Tensor log_scale_, update_out_, pin_targets_;
    torch::Tensor reduce_stats_, h0_, v_, dir_, pool_acc_, coarse_acc_, coarse_h_, coarse_out_;
    TinyNedoCudaBuffers buf_{};
    cudaGraphExec_t graph_exec_ = nullptr;
    int cached_sub_ = -1, cached_iter_ = -1;
    bool cached_wmma_ = false;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<PyTinyNedoCudaSolver>(m, "TinyNedoCudaSolver")
        .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor>())
        .def("forward_only", &PyTinyNedoCudaSolver::forward_only)
        .def("step", &PyTinyNedoCudaSolver::step)
        .def("positions", &PyTinyNedoCudaSolver::positions);
}
