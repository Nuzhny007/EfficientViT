#pragma once

#include "TorchHeader.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <functional>
#include <optional>

///
/// Hardswish: x * relu6(x + 3) / 6.
/// Реализован вручную, так как torch::nn::Hardswish отсутствует
/// в используемой версии LibTorch (есть только ATen-операция).
class HardswishImpl : public torch::nn::Module
{
public:
	virtual ~HardswishImpl() = default;

	torch::Tensor forward(torch::Tensor x)
	{
		return x * torch::clamp(x + 3.0, 0.0, 6.0) / 6.0;
	}
};
TORCH_MODULE(Hardswish);

inline std::unordered_map<std::string, std::shared_ptr<torch::nn::Module>> REGISTERED_ACT_DICT;

//Initialize registered activation functions
inline void register_activation_functions()
{
	REGISTERED_ACT_DICT["relu"] = torch::nn::ReLU().ptr();
	REGISTERED_ACT_DICT["relu6"] = torch::nn::ReLU6().ptr();
	REGISTERED_ACT_DICT["hswish"] = Hardswish().ptr();
	REGISTERED_ACT_DICT["silu"] = torch::nn::SiLU().ptr();
	REGISTERED_ACT_DICT["gelu"] = torch::nn::GELU(torch::nn::GELUOptions().approximate("tanh")).ptr();
}

// Function to build an activation function
inline std::shared_ptr<torch::nn::Module> build_act(const std::string &name)
{
	//Empty name means "no activation"
	if (name.empty())
		return nullptr;

	if (REGISTERED_ACT_DICT.find(name) != REGISTERED_ACT_DICT.end())
	{
		return REGISTERED_ACT_DICT[name];
	} else {
		throw std::runtime_error("build_act: unregistered activation " + name);
	}
}


///!!!Придумать как избавиться от этого
inline torch::Tensor forward_act(std::shared_ptr<torch::nn::Module> act, torch::Tensor x, const std::string &name)
{
	if (name == "relu")
		return act->as<torch::nn::ReLU>()->forward(x);
	if (name == "relu6")
		return act->as<torch::nn::ReLU6>()->forward(x);
	if (name == "hswish")
		return act->as<Hardswish>()->forward(x);
	if (name == "silu")
		return act->as<torch::nn::SiLU>()->forward(x);
	if (name == "gelu")
		return act->as<torch::nn::GELU>()->forward(x);

	if (!(name == "relu" || name == "relu6" || name == "hswish" || name == "silu" || name == "gelu"))
		throw std::runtime_error("forward_act error: unknown activation name " + name);

	return torch::Tensor();
}


///!!!Придумать как избавиться от этого
template <typename TSequential>
inline void add_to_seq_act(TSequential seq, std::shared_ptr<torch::nn::Module> act, const std::string &name)
{
	if (name == "relu")
		seq->push_back(/*std::make_shared */*act->as<torch::nn::ReLU>());
	if (name == "relu6")
		seq->push_back(/*std::make_shared */*act->as<torch::nn::ReLU6>());
	if (name == "hswish")
		seq->push_back(/*std::make_shared */*act->as<Hardswish>());
	if (name == "silu")
		seq->push_back(/*std::make_shared */*act->as<torch::nn::SiLU>());
	if (name == "gelu")
		seq->push_back(/*std::make_shared */*act->as<torch::nn::GELU>());

	if (!(name == "relu" || name == "relu6" || name == "hswish" || name == "silu" || name == "gelu"))
		throw std::runtime_error("add_to_seq_act error: unknown activation name " + name);
}