#pragma once

#include "TorchHeader.h"

#include <unordered_map>
#include <memory>


///Example:
///LayerNorm2d model(LayerNormOptions({2, 2}).elementwise_affine(false).eps(2e-5));
class LayerNorm2dImpl : public torch::nn::LayerNormImpl {
private:
public:
	LayerNorm2dImpl(std::vector<int64_t> normalized_shape) : LayerNorm2dImpl(torch::nn::LayerNormOptions(normalized_shape)) {}
	explicit LayerNorm2dImpl(torch::nn::LayerNormOptions options) : torch::nn::LayerNormImpl(options){};
	virtual ~LayerNorm2dImpl() {}

	torch::Tensor forward(torch::Tensor x) 
	{
		auto out = x - x.mean({1}, true);
		out = out / torch::sqrt(torch::square(out).mean({1}, true) + options.eps());
		if (options.elementwise_affine())
			out = out * weight.view({1, -1, 1, 1}) + bias.view({1, -1, 1, 1});
		return out;
	}
};		//LayerNorm2dImpl
TORCH_MODULE(LayerNorm2d);


///
class TritonRMSNorm2dImpl : public torch::nn::Module {
private:
	torch::Tensor Weight;
	torch::Tensor Bias;
	float Eps;
	bool ElementwiseAffine;
	bool bias_;
public:
	explicit TritonRMSNorm2dImpl(
		int64_t num_channels,
		float eps = 1e-5,
		bool elementwise_affine = true,
		bool bias = true
	) : Eps(eps), ElementwiseAffine(elementwise_affine), bias_(bias)
	{
		if (elementwise_affine)
		{
			Weight = register_parameter("weight", torch::ones({ num_channels }));
			if (bias) {
				this->Bias = register_parameter("bias", torch::zeros({ num_channels }));
			} else {
				this->Bias = torch::Tensor();
			}
		}
		else {
			this->Weight = torch::Tensor();
			this->Bias = torch::Tensor();
		}
	}

	torch::Tensor forward(torch::Tensor x)
	{
		//Input shape: [N, C, H, W]
		//Matches Python TritonRMSNorm2d: RMS is computed over channels (dim=1)
		//independently for every spatial position, then affine is applied and
		//the result is written back in the input dtype.
		auto input_dtype = x.dtype();
		auto x_f = x.to(torch::kFloat32);

		//Mean square over C only: [N, 1, H, W]
		auto mean_square = x_f.pow(2).mean(1, /*keepdim=*/true);
		auto rrms = torch::rsqrt(mean_square + Eps);
		auto out = x_f * rrms;

		if (ElementwiseAffine && Weight.defined())
		{
			auto weight = Weight.to(torch::kFloat32).view({ 1, -1, 1, 1 });
			out = out * weight;

			if (bias_ && Bias.defined())
			{
				auto bias = Bias.to(torch::kFloat32).view({ 1, -1, 1, 1 });
				out = out + bias;
			}
		}

		return out.to(input_dtype);
	}
};
TORCH_MODULE(TritonRMSNorm2d);

inline std::unordered_map<std::string, std::shared_ptr<torch::nn::Module>> REGISTERED_NORM_DICT;

//Initialize registered norms
inline void register_norms()
{
	REGISTERED_NORM_DICT["bn2d"] = nullptr;	//std::make_shared<torch::nn::AnyModule>(torch::nn::BatchNorm2d());
	REGISTERED_NORM_DICT["ln"] = nullptr;		//std::make_shared<torch::nn::AnyModule>(torch::nn::LayerNorm());
	REGISTERED_NORM_DICT["ln2d"] = nullptr;	// std::make_shared<torch::nn::AnyModule>(LayerNorm2d());
	REGISTERED_NORM_DICT["trms2d"] = nullptr;	//TritonRMSNorm2d().ptr();			!!!
}

//Function to build a norm function
inline std::shared_ptr<torch::nn::Module> build_norm(
	const std::string &name,
	const int64_t &num_features
	//const std::unordered_map<std::string, double> &kwargs
){
	//Empty name means "no normalization"
	if (name.empty())
		return nullptr;

	if (REGISTERED_NORM_DICT.find(name) == REGISTERED_NORM_DICT.end())
		throw std::runtime_error("build_norm: unregistered norm " + name);

	std::shared_ptr<torch::nn::Module> result;
	if (name == "bn2d")
		result = torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions({num_features})/*.eps(1e-5).momentum(0.1).affine(true).track_running_stats(true)*/).ptr();
	else if (name == "ln")
		result = torch::nn::LayerNorm(torch::nn::LayerNormOptions({num_features})/*.elementwise_affine(elementwise_affine).eps(eps)*/).ptr();
	else if (name == "ln2d")
		result = LayerNorm2d(torch::nn::LayerNormOptions({num_features})/*.elementwise_affine(elementwise_affine).eps(eps)*/).ptr();
	else if (name == "trms2d")
		result = TritonRMSNorm2d(num_features).ptr();
	else
		throw std::runtime_error("build_norm: unregistered norm " + name);

	return result;
}


///!!!Придумать как избавиться от этого
inline torch::Tensor forward_norm(std::shared_ptr<torch::nn::Module> norm, torch::Tensor x, const std::string &name)
{
	if (name == "bn2d")
		return norm->as<torch::nn::BatchNorm2d>()->forward(x);
	if (name == "ln")
		return norm->as<torch::nn::LayerNorm>()->forward(x);
	if (name == "ln2d")
		return norm->as<LayerNorm2d>()->forward(x);
	if (name == "trms2d")
		return norm->as<TritonRMSNorm2d>()->forward(x);

	if (!(name == "bn2d" || name == "ln" || name == "ln2d" || name == "trms2d"))
		throw std::runtime_error("forward_norm error: unknown norm name " + name);

	return torch::Tensor();
}


///!!!Придумать как избавиться от этого
template <typename TSequential>
inline void add_to_seq_norm(TSequential seq, std::shared_ptr<torch::nn::Module> norm, const std::string &name)
{
	if (name == "bn2d")
		seq->push_back(/*std::make_shared */*norm->as<torch::nn::BatchNorm2d>());
	if (name == "ln")
		seq->push_back(/*std::make_shared */*norm->as<torch::nn::LayerNorm>());
	if (name == "ln2d")
		seq->push_back(/*std::make_shared */*norm->as<LayerNorm2d>());
	if (name == "trms2d")
		seq->push_back(/*std::make_shared */*norm->as<TritonRMSNorm2d>());

	if (!(name == "bn2d" || name == "ln" || name == "ln2d" || name == "trms2d"))
		throw std::runtime_error("add_to_seq_norm error: unknown norm name " + name);
}
