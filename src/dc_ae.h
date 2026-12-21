#pragma once

#include "act.h"
#include "norm.h"
#include "opt.h"

#include "safetensors.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

struct EncoderConfig {
	int in_channels = -1;
	int latent_channels = -1;
	std::vector<int> width_list = { 128, 256, 512, 512, 1024, 1024 };
	std::vector<int> depth_list = { 2, 2, 2, 2, 2, 2 };
	std::variant<std::string, std::vector<std::string>> block_type = "ResBlock";
	//std::variant<std::string, std::vector<std::string>> norm = "trms2d";
	//std::variant<std::string, std::vector<std::string>> act = "silu";
	std::string norm = "trms2d";
	std::string act = "silu";
	std::string downsample_block_type = "ConvPixelUnshuffle";
	bool downsample_match_channel = true;
	/*std::optional<*/std::string/*>*/ downsample_shortcut = "averaging";
	/*std::optional<*/std::string/*>*/ out_norm = ""/* = {}*/;
	/*std::optional<*/std::string/*>*/ out_act = ""/*= {}*/;
	/*std::optional<*/std::string/*>*/ out_shortcut = "averaging";
	bool double_latent = false;
};

struct DecoderConfig {
	int in_channels = -1;
	int latent_channels = -1;
	std::optional<std::string> in_shortcut = "duplicating";
	std::vector<int> width_list = { 128, 256, 512, 512, 1024, 1024 };
	std::vector<int> depth_list = { 2, 2, 2, 2, 2, 2 };
	std::variant<std::string, std::vector<std::string>> block_type = "ResBlock";
	std::variant<std::string, std::vector<std::string>> norm = "trms2d";
	std::variant<std::string, std::vector<std::string>> act = "silu";
	std::string upsample_block_type = "ConvPixelShuffle";
	bool upsample_match_channel = true;
	std::string upsample_shortcut = "duplicating";
	std::string out_norm = "trms2d";
	std::string out_act = "relu";
};

struct DCAEConfig {
	int in_channels;
	int latent_channels;
	EncoderConfig encoder;
	DecoderConfig decoder;
	bool use_quant_conv = false;

	std::string pretrained_path,
		pretrained_source = "dc-ae";

	std::optional<float> scaling_factor = {1.f};

	DCAEConfig(int in_ch = 3,	int latent_ch = 32)
		: in_channels(in_ch), latent_channels(latent_ch)
	{
		encoder.in_channels = in_channels;
		encoder.latent_channels = latent_channels;
		decoder.in_channels = in_channels;
		decoder.latent_channels = latent_channels;
	}
};


///
inline void add_to_seq_block(
	StackSequential seq,
	const std::string &block_type,
	int in_channels,
	int out_channels,
	const std::optional<std::string> &norm,
	const std::optional<std::string> &act
) {
	if (block_type == "ResBlock")
	{
		if (in_channels != out_channels)
			throw std::invalid_argument("build_block error: For ResBlock, in_channels must be equal to out_channels.");

		auto main_block = /*std::make_shared<*/ResBlock/*>*/(
			in_channels,
			out_channels,
			3/*kernel_size*/,
			1/*stride*/,
			c10::nullopt/*mid_channels*/,
			1.0/*expand_ratio*/,
			std::make_pair(true, false),
			std::make_pair("", norm.value_or("")),
			std::make_pair(act.value_or(""), "")
		);

		auto block = ResidualBlock<ResBlock, IdentityLayer>(main_block, IdentityLayer());
		seq->push_back(block);
	}	else if (block_type == "EViT_GLU") {
		if (in_channels != out_channels)
			throw std::invalid_argument("build_block error: For EViT_GLU, in_channels must be equal to out_channels.");

		auto block = EfficientViTBlock(in_channels, 1.0 /*heads_ratio*/, 32/*dim*/, 4.0f/*expand_ratio*/, std::vector<int>{}/*scales*/, norm.value_or(""), act.value_or(""), std::string("LiteMLA")/*context_module*/, std::string("GLUMBConv")/*local_module*/);
		seq->push_back(block);
	}	else if (block_type == "EViTS5_GLU") {
		if (in_channels != out_channels)
			throw std::invalid_argument("build_block error: For EViTS5_GLU, in_channels must be equal to out_channels.");

		auto block = EfficientViTBlock(in_channels, 1.0 /*heads_ratio*/, 32/*dim*/, 4.0f/*expand_ratio*/, std::vector<int>{5}/*scales*/, norm.value_or(""), act.value_or(""), std::string("LiteMLA")/*context_module*/, std::string("GLUMBConv")/*local_module*/);
		return seq->push_back(block);
	}	else {
		throw std::invalid_argument("build_block error: block_type " + block_type + " is not supported");
	}
}



///
inline void add_to_seq_stage_main(
	StackSequential seq,
	int width,
	int depth,
	const std::variant<std::string, std::vector<std::string>> &block_type,
	const std::string &norm,
	const std::string &act,
	int input_width
) {

	if (std::holds_alternative<std::string>(block_type))		//Если block_type является строкой
	{
		for (int d = 0; d < depth; d++)
		{
			auto current_block_type = std::get<std::string>(block_type);
			add_to_seq_block(
				seq,
				current_block_type,
				d > 0 ? width : input_width,
				width,
				norm,
				act
			);
		}
	} else if (std::holds_alternative<std::vector<std::string>>(block_type)) {			//Если block_type является вектором строк
		const auto &block_types = std::get<std::vector<std::string>>(block_type);
		if (depth != static_cast<int>(block_types.size()))
			throw std::invalid_argument("add_to_seq_stage_main error: If block_type is a list, its length must be equal to depth.");

		for (int d = 0; d < depth; d++)
		{
			auto current_block_type = block_types[d];
			add_to_seq_block(
				seq,
				current_block_type,
				d > 0 ? width : input_width,
				width,
				norm,
				act
			);
		}
	} else {
		throw std::invalid_argument("add_to_seq_stage_main error: block_type must be a string or a list of strings.");
	}
}


///
inline void add_to_seq_downsample_block(
	StackSequential seq,
	const std::string &block_type,
	int in_channels,
	int out_channels,
	const std::optional<std::string> &shortcut)
{
	if (block_type == "Conv")
	{
		auto block_module = ConvLayer(
			in_channels,
			out_channels,
			3, // kernel_size
			2, /*stride*/
			1, /*dilation*/
			1, /*groups*/
			true /*use_bias*/,
			0 /*dropuot*/,
			"",	/*norm*/
			""	/*act*/
		);

		if (shortcut.has_value())
		{
			if (shortcut.value() == "averaging")
			{
				auto shortcut_block = PixelUnshuffleChannelAveragingDownSampleLayer(in_channels, out_channels, 2);
				seq->push_back(ResidualBlock<ConvLayer, PixelUnshuffleChannelAveragingDownSampleLayer>(
						block_module,
						shortcut_block
					));
			} else {
				throw std::invalid_argument("build_downsample_block error: shortcut " + *shortcut + " is not supported for downsample");
			}
		} else {
			seq->push_back(block_module);
		}
	} else if (block_type == "ConvPixelUnshuffle") {
		auto block_module = ConvPixelUnshuffleDownSampleLayer(in_channels, out_channels, 3, 2);

		if (shortcut.has_value())
		{
			if (shortcut.value() == "averaging")
			{
				auto shortcut_block = PixelUnshuffleChannelAveragingDownSampleLayer(in_channels, out_channels, 2);
				seq->push_back(
					ResidualBlock<ConvPixelUnshuffleDownSampleLayer, PixelUnshuffleChannelAveragingDownSampleLayer>(
						block_module,
						shortcut_block
					));
			} else {
				throw std::invalid_argument("build_downsample_block error: shortcut " + *shortcut + " is not supported for downsample");
			}
		} else {
			seq->push_back(block_module);
		}
	} else {
		throw std::invalid_argument("build_downsample_block error: block_type " + block_type + " is not supported for downsampling");
	}
}


///
inline void add_to_seq_upsample_block(
	StackSequential seq,
	const std::string &block_type,
	int in_channels,
	int out_channels,
	const std::optional<std::string> &shortcut
) {

	if (block_type == "ConvPixelShuffle")
	{
		auto cpsus_layer = ConvPixelShuffleUpSampleLayer(in_channels, out_channels, 3, 2);

		if (shortcut.has_value())
		{
			if (shortcut.value() == "duplicating")
			{
				auto shortcut_block = ChannelDuplicatingPixelUnshuffleUpSampleLayer(in_channels, out_channels, 2);
				seq->push_back(
					ResidualBlock<ConvPixelShuffleUpSampleLayer, ChannelDuplicatingPixelUnshuffleUpSampleLayer>(
						cpsus_layer,
						shortcut_block
					)/*.ptr()*/
				);
			} else {
				throw std::invalid_argument("add_to_seq_upsample_block error: shortcut " + *shortcut + " is not supported for upsample");
			}
		} else {
			seq->push_back(cpsus_layer);
		}
	} else if (block_type == "InterpolateConv") {
		auto icus_layer = InterpolateConvUpSampleLayer(in_channels, out_channels, 3, 2);

		if (shortcut.has_value())
		{
			if (shortcut.value() == "duplicating")
			{
				auto shortcut_block = ChannelDuplicatingPixelUnshuffleUpSampleLayer(in_channels, out_channels, 2);
				seq->push_back(
					ResidualBlock<InterpolateConvUpSampleLayer, ChannelDuplicatingPixelUnshuffleUpSampleLayer>(
						icus_layer,
						shortcut_block
					)/*.ptr()*/
				);
			} else {
				throw std::invalid_argument("add_to_seq_upsample_block error: shortcut " + *shortcut + " is not supported for upsample");
			}
		} else {
			seq->push_back(icus_layer);
		}
	} else {
		throw std::invalid_argument("add_to_seq_upsample_block error: block_type " + block_type + " is not supported for upsampling");
	}
}


///
inline StackSequential build_encoder_project_in_block(
	int in_channels,
	int out_channels,
	int factor,
	const std::string &downsample_block_type
) {
	StackSequential seq;

	if (factor == 1)
	{
		seq->push_back(ConvLayer(
			in_channels,
			out_channels,
			3, /*kernel_size*/
			1, /*stride*/
			1, /*dilation*/
			1, /*groups*/
			true, /*use_bias*/
			0, /*dropout*/
			"",
			""
		));
	} else if (factor == 2) {
		add_to_seq_downsample_block(seq, downsample_block_type, in_channels, out_channels, std::nullopt);
	} else {
		throw std::invalid_argument("build_encoder_project_in_block error: downsample factor " + std::to_string(factor) + " is not supported for encoder project in");
	}

	return seq;
}


///
inline StackSequential build_encoder_project_out_block(
	const int in_channels,
	const int out_channels,
	const std::string &norm,
	const std::string &act,
	const std::optional<std::string> &shortcut
) {
	StackSequential seq;
	std::shared_ptr<torch::nn::Module> norm_module = build_norm(norm, /*?*/in_channels/*?*/);
	if (norm_module != nullptr)
		add_to_seq_norm(seq, norm_module, norm);		//seq->push_back(norm_module.ptr());

	std::shared_ptr<torch::nn::Module> act_module = build_act(act);
	if (act_module != nullptr)
		add_to_seq_act(seq, act_module, act);		//seq->push_back(act_module);

	seq->push_back(
		ConvLayer(
			in_channels,
			out_channels,
			3, /*kernel_size*/
			1, /*stride*/
			1, /*dilation*/
			1, /*groups*/
			true, /*use_bias*/
			0, /*dropout*/
			"",
			""
		)
	);

	StackSequential result;
	if (shortcut)
	{
		if (*shortcut == "averaging")
		{
			auto shortcut_block = PixelUnshuffleChannelAveragingDownSampleLayer(in_channels, out_channels, 1);
			result->push_back(ResidualBlock<StackSequential, PixelUnshuffleChannelAveragingDownSampleLayer>(
				seq,
				shortcut_block
			));
		} else {
			throw std::invalid_argument("build_downsample_block error: shortcut " + *shortcut + " is not supported for downsample");
		}
	} else {
		result = seq;
	}

	return result;
}


///
inline StackSequential build_decoder_project_in_block(
	int in_channels,
	int out_channels,
	const std::optional<std::string> &shortcut
){
	StackSequential seq;
	auto block_module = ConvLayer(
			in_channels,
			out_channels,
			3, /*kernel_size*/
			1, /*stride*/
			1, /*dilation*/
			1, /*groups*/
			true, /*use_bias*/
			0, /*dropout*/
			"",
			""
		);

	if (shortcut.has_value())
	{
		if (shortcut.value() == "duplicating")
		{
			auto shortcut_block = ChannelDuplicatingPixelUnshuffleUpSampleLayer(in_channels, out_channels, 1);
			seq->push_back(ResidualBlock<ConvLayer, ChannelDuplicatingPixelUnshuffleUpSampleLayer>(
				block_module,
				shortcut_block
			));
		} else {
			throw std::invalid_argument("build_decoder_project_in_block error: shortcut " + *shortcut + " is not supported for decoder project in");
		}
	} else {
		seq->push_back(block_module);
	}

	return seq;
}


///
inline StackSequential build_decoder_project_out_block(
	const int in_channels,
	const int out_channels,
	const int factor,
	const std::string &upsample_block_type,
	const std::string &norm,
	const std::string &act
) {
	StackSequential seq;
	std::shared_ptr<torch::nn::Module> norm_module = build_norm(norm, in_channels);
	if (norm_module != nullptr)
		add_to_seq_norm(seq, norm_module, norm);		//seq->push_back(norm_module);

	std::shared_ptr<torch::nn::Module> act_module = build_act(act);
	if (act_module != nullptr)
		add_to_seq_act(seq, act_module, act);		//seq->push_back(act_module);

	if (factor == 1)
	{
		seq->push_back(
			ConvLayer(
				in_channels,
				out_channels,
				3, /*kernel_size*/
				1, /*stride*/
				1, /*dilation*/
				1, /*groups*/
				true, /*use_bias*/
				0, /*dropout*/
				"",
				""
			)
		);
	} else if (factor == 2) {
		add_to_seq_upsample_block(seq, upsample_block_type, in_channels, out_channels, std::nullopt);		//seq->push_back(build_upsample_block(upsample_block_type, in_channels, out_channels, std::nullopt));
	} else {
		throw std::invalid_argument("build_decoder_project_out_block error: upsample factor " + std::to_string(factor) + " is not supported for decoder project out");
	}

	return seq;
}


///
class EncoderImpl : public torch::nn::Module {
private:
	EncoderConfig Config;
	size_t NumStages;
	StackSequential ProjectIn{nullptr},
		ProjectOut{nullptr};
	std::vector<StackSequential> Stages;
public:
	EncoderImpl(const EncoderConfig &cfg) : Config(cfg)
	{
		NumStages = cfg.width_list.size();
		TORCH_CHECK(cfg.depth_list.size() == NumStages);
		TORCH_CHECK(cfg.width_list.size() == NumStages);
		if (std::holds_alternative<std::vector<std::string>>(cfg.block_type))
			TORCH_CHECK(std::get<std::vector<std::string>>(cfg.block_type).size() == NumStages);
		
		ProjectIn = build_encoder_project_in_block(
			cfg.in_channels,
			cfg.depth_list[0] > 0 ? cfg.width_list[0] : cfg.width_list[1],
			cfg.depth_list[0] > 0 ? 1 : 2,
			cfg.downsample_block_type
		);

		for (size_t stage_id = 0; stage_id < NumStages; stage_id++)
		{
			int width = cfg.width_list[stage_id];
			int depth = cfg.depth_list[stage_id];
			std::string block_type;
			if (std::holds_alternative<std::vector<std::string>>(cfg.block_type))
			{
				block_type = std::get<std::vector<std::string>>(cfg.block_type)[stage_id];
			} else {
				block_type = std::get<std::string>(cfg.block_type);
			}

			StackSequential stage;
			add_to_seq_stage_main(stage, width, depth, block_type, cfg.norm, cfg.act, width);

			if ((stage_id < NumStages - 1) && depth > 0)
			{
				int next_width = cfg.downsample_match_channel ? cfg.width_list[stage_id + 1] : width;
				add_to_seq_downsample_block(
					stage,
					cfg.downsample_block_type,
					width,
					next_width,
					cfg.downsample_shortcut
				);
			}
			Stages.push_back(stage);
		}

		ProjectOut = build_encoder_project_out_block(
			cfg.width_list.back(),
			cfg.double_latent ? 2 * cfg.latent_channels : cfg.latent_channels,
			cfg.out_norm,
			cfg.out_act,
			cfg.out_shortcut
		);

		register_module("project_in", ProjectIn);
		for (size_t i = 0; i < Stages.size(); ++i)
			register_module("stages" + std::to_string(i), Stages[i]);
		register_module("project_out", ProjectOut);
	}

	torch::Tensor forward(torch::Tensor x)
	{
		x = ProjectIn->forward(x);
		for (const auto &stage : Stages)
		{
			if (!stage.is_empty() && !stage->is_empty())
			{
				x = stage.ptr()->forward(x);
			}
		}
		x = ProjectOut->forward(x);
		return x;
	}
};
TORCH_MODULE(Encoder);


///
class DecoderImpl : public torch::nn::Module {
private:
	DecoderConfig Config;
	size_t NumStages;
	StackSequential ProjectIn{nullptr},
		ProjectOut{nullptr};
	std::vector<StackSequential> stages_;
public:
	DecoderImpl(const DecoderConfig &cfg) : Config(cfg)
	{
		NumStages = cfg.width_list.size();
		TORCH_CHECK(cfg.depth_list.size() == NumStages);
		TORCH_CHECK(cfg.width_list.size() == NumStages);
		if (std::holds_alternative<std::vector<std::string>>(cfg.block_type))
			TORCH_CHECK(std::get<std::vector<std::string>>(cfg.block_type).size() == NumStages);
		if (std::holds_alternative<std::vector<std::string>>(cfg.norm))
			TORCH_CHECK(std::get<std::vector<std::string>>(cfg.norm).size() == NumStages);
		if (std::holds_alternative<std::vector<std::string>>(cfg.act))
			TORCH_CHECK(std::get<std::vector<std::string>>(cfg.act).size() == NumStages);

		ProjectIn = build_decoder_project_in_block(
			cfg.latent_channels,
			cfg.width_list.back(),
			cfg.in_shortcut
		);

		for (int stage_id = static_cast<int>(NumStages) - 1; stage_id >= 0; stage_id--)
		{
			int width = cfg.width_list[stage_id];
			int depth = cfg.depth_list[stage_id];

			StackSequential stage;
			if ((stage_id < NumStages - 1) && depth > 0)
			{
				int next_width = cfg.upsample_match_channel ? width : cfg.width_list[stage_id + 1];
				add_to_seq_upsample_block(
					stage,
					cfg.upsample_block_type,
					cfg.width_list[stage_id + 1],
					next_width,
					cfg.upsample_shortcut
				);
			}

			std::string block_type;
			if (std::holds_alternative<std::vector<std::string>>(cfg.block_type))
			{
				block_type = std::get<std::vector<std::string>>(cfg.block_type)[stage_id];
			} else {
				block_type = std::get<std::string>(cfg.block_type);
			}

			std::string norm;
			if (std::holds_alternative<std::vector<std::string>>(cfg.norm))
			{
				norm = std::get<std::vector<std::string>>(cfg.norm)[stage_id];
			} else {
				norm = std::get<std::string>(cfg.norm);
			}

			std::string act;
			if (std::holds_alternative<std::vector<std::string>>(cfg.act))
			{
				act = std::get<std::vector<std::string>>(cfg.act)[stage_id];
			} else {
				act = std::get<std::string>(cfg.act);
			}

			int input_width = cfg.upsample_match_channel ? width : cfg.width_list[std::min(size_t(stage_id + 1), NumStages - 1)];
			add_to_seq_stage_main(stage, width, depth, block_type, norm, act, input_width);

			stages_.insert(stages_.begin(), stage);
		}

		ProjectOut = build_decoder_project_out_block(
			cfg.depth_list[0] > 0 ? cfg.width_list[0] : cfg.width_list[1],
			cfg.in_channels,
			cfg.depth_list[0] > 0 ? 1 : 2,
			cfg.upsample_block_type,
			cfg.out_norm,
			cfg.out_act
		);

		register_module("project_in", ProjectIn);		
		//for (size_t i = 0; i < stages_.size(); i++)
		for (int i = static_cast<int>(NumStages) - 1; i >= 0; i--)
		{
			register_module("stages" + std::to_string(i), stages_[i]);
		}
		register_module("project_out", ProjectOut);
	}

	torch::Tensor forward(torch::Tensor x)
	{
		x = ProjectIn->forward(x);
		//reverse
		for (auto it = stages_.rbegin(); it != stages_.rend(); it++)
		{
			if (!(*it).is_empty() && !(*it)->is_empty())
				x = (*it).ptr()->forward(x);
		}
		x = ProjectOut->forward(x);
		return x;
	}

	size_t GetNumStages() { return NumStages; }
};
TORCH_MODULE(Decoder);


///
class DCAEImpl : public torch::nn::Module {
private:
	DCAEConfig cfg_;
public:
	Encoder encoder_{nullptr};
	Decoder decoder_{nullptr};

	DCAEImpl(const DCAEConfig &cfg) : cfg_(cfg)
	{
		encoder_ = Encoder(cfg.encoder);
		decoder_ = Decoder(cfg.decoder);

		register_module("encoder", encoder_);		//???
		register_module("decoder", decoder_);		//???

		int64_t params_count = 0;
		for (const auto &p : this->parameters())
			params_count += p.numel();
		std::cout << "Model params count: " << params_count << std::endl;

		if (!cfg.pretrained_path.empty())
			load_model(torch::nn::ModuleHolder<DCAEImpl>(*this), cfg.pretrained_source, cfg.pretrained_path, torch::kCPU/*cfg_.Device*/);
	}

	static bool is_numeric_component(const std::string &s)
	{
		return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
	}

	static std::vector<std::string> split_name(const std::string &name)
	{
		std::vector<std::string> parts;
		size_t start = 0;
		while (true)
		{
			const size_t dot = name.find('.', start);
			if (dot == std::string::npos)
			{
				parts.push_back(name.substr(start));
				break;
			}
			parts.push_back(name.substr(start, dot - start));
			start = dot + 1;
		}
		return parts;
	}

	static std::string join_name(const std::vector<std::string> &parts)
	{
		std::string result;
		for (size_t i = 0; i < parts.size(); i++)
		{
			if (i > 0)
				result += '.';
			result += parts[i];
		}
		return result;
	}

	static std::string shape_to_string(const std::vector<int64_t> &shape)
	{
		std::string result = "[";
		for (size_t i = 0; i < shape.size(); i++)
		{
			if (i > 0)
				result += ", ";
			result += std::to_string(shape[i]);
		}
		return result + "]";
	}

	///Преобразует имя параметра C++-модели в имя ключа Python-чекпоинта.
	///Правила:
	///  stagesN               -> stages.N.op_list
	///  project_in.N          -> project_in
	///  encoder.project_out.N -> encoder.project_out
	///  decoder.project_out.N -> decoder.project_out.op_list.N
	///  main.N                -> main.op_list.N
	static std::string modify_param_name(const std::string &name)
	{
		const std::vector<std::string> parts = split_name(name);
		std::vector<std::string> result;
		const bool is_decoder = !parts.empty() && parts[0] == "decoder";

		for (size_t i = 0; i < parts.size(); i++)
		{
			const std::string &part = parts[i];

			// "stages1" -> "stages.1.op_list"
			if (part.size() > 6 && part.compare(0, 6, "stages") == 0 && is_numeric_component(part.substr(6)))
			{
				result.push_back("stages");
				result.push_back(part.substr(6));
				result.push_back("op_list");
				continue;
			}

			// "project_in.0..." -> "project_in..."
			if (part == "project_in" && i + 1 < parts.size() && is_numeric_component(parts[i + 1]))
			{
				result.push_back(part);
				i++;
				continue;
			}

			// encoder: "project_out.0..." -> "project_out..."
			// decoder: "project_out.0..." -> "project_out.op_list.0..."
			if (part == "project_out" && i + 1 < parts.size() && is_numeric_component(parts[i + 1]))
			{
				result.push_back(part);
				if (is_decoder)
					result.push_back("op_list");
				else
					i++;
				continue;
			}

			// "main.0..." -> "main.op_list.0..."
			if (part == "main" && i + 1 < parts.size() && is_numeric_component(parts[i + 1]))
			{
				result.push_back(part);
				result.push_back("op_list");
				continue;
			}

			result.push_back(part);
		}

		return join_name(result);
	}

	static void load_model(torch::nn::ModuleHolder<DCAEImpl> model, const std::string &pretrained_source, const std::string &pretrained_path, torch::Device device)
	{
		std::cout << "loading model weights..." << std::endl;

		if (pretrained_source != "dc-ae")
			throw std::runtime_error("Unsupported pretrained_source '" + pretrained_source + "'; supported: dc-ae");

		torch::NoGradGuard no_grad;

		//1. Читаем и валидируем заголовок, не загружая данные тензоров.
		const safetensors::FileHeader header = safetensors::read_safetensors_header(pretrained_path);

		//2. Строим соответствие "ключ в файле" -> тензор модели.
		struct Target
		{
			std::string file_key;
			torch::Tensor tensor;
			std::string model_key;
		};
		std::vector<Target> targets;
		std::unordered_set<std::string> known_keys;

		auto add_target = [&](const std::string &model_key, const torch::Tensor &tensor)
		{
			const std::string file_key = modify_param_name(model_key);
			known_keys.insert(file_key);
			targets.push_back({ file_key, tensor, model_key });
		};

		for (const auto &param : model->named_parameters())
			add_target(param.key(), param.value());
		for (const auto &buffer : model->named_buffers())
			add_target(buffer.key(), buffer.value());

		std::vector<std::string> missing;
		std::vector<std::string> mismatched;
		std::vector<std::string> unexpected;

		for (const auto &target : targets)
		{
			const auto it = header.tensors.find(target.file_key);
			if (it == header.tensors.end())
			{
				missing.push_back(target.file_key + " (model key: " + target.model_key + ")");
				continue;
			}
			const auto expected = target.tensor.sizes().vec();
			if (it->second.shape != expected)
			{
				mismatched.push_back(target.file_key + ": model expects " + shape_to_string(expected) +
					", file contains " + shape_to_string(it->second.shape));
			}
		}

		for (const auto &[key, info] : header.tensors)
		{
			if (known_keys.find(key) == known_keys.end())
				unexpected.push_back(key);
		}

		auto format_list = [](const std::vector<std::string> &items)
		{
			std::string result;
			for (size_t i = 0; i < items.size(); i++)
			{
				if (i > 0)
					result += "\n  ";
				result += items[i];
			}
			return result;
		};

		std::vector<std::string> errors;
		if (!missing.empty())
			errors.push_back("Missing parameters in checkpoint:\n  " + format_list(missing));
		if (!mismatched.empty())
			errors.push_back("Parameter shape mismatch:\n  " + format_list(mismatched));
		if (!unexpected.empty())
			errors.push_back("Unexpected tensors in checkpoint:\n  " + format_list(unexpected));

		if (!errors.empty())
		{
			std::string message = "Failed to load weights from " + pretrained_path;
			for (const auto &error : errors)
				message += "\n" + error;
			throw std::runtime_error(message);
		}

		//3. Читаем тензоры по одному и копируем прямо в параметры/буферы модели.
		//   Пиковая память: один временный тензор + веса модели.
		std::unordered_map<std::string, torch::Tensor> target_by_key;
		target_by_key.reserve(targets.size());
		for (const auto &target : targets)
			target_by_key.emplace(target.file_key, target.tensor);

		int64_t loaded = 0;
		safetensors::read_safetensors_tensors(pretrained_path, header,
			[&](const std::string &file_key, const safetensors::TensorInfo &, torch::Tensor &&cpu_tensor)
			{
				const auto it = target_by_key.find(file_key);
				if (it == target_by_key.end())
					return; // validated above; should not happen

				auto &destination = it->second;
				if (device.type() == torch::kCPU)
					destination.detach_().copy_(cpu_tensor);
				else
					destination.detach_().copy_(cpu_tensor.to(device));
				loaded++;
			});

		std::cout << "Loaded " << loaded << " tensors ("
			<< model->named_parameters().size() << " parameters and "
			<< model->named_buffers().size() << " buffers) from " << pretrained_path << std::endl;
	}

	int spatial_compression_ratio() const
	{
		return 1 << (static_cast<int>(decoder_.ptr()->GetNumStages()) - 1);
	}

	torch::Tensor encode(torch::Tensor x)
	{
		x = encoder_->forward(x);
		return x;
	}

	torch::Tensor decode(torch::Tensor x)
	{
		x = decoder_->forward(x);
		return x;
	}

	///Кодирует изображение и возвращает латент в масштабе diffusion-модели
	///(latent * scaling_factor), как это делает Python-пайплайн.
	torch::Tensor encode_scaled(torch::Tensor x)
	{
		TORCH_CHECK(cfg_.scaling_factor.has_value(), "encode_scaled: scaling_factor is not set");
		return encode(x) * cfg_.scaling_factor.value();
	}

	///Принимает латент в масштабе diffusion-модели и декодирует его
	///(latent / scaling_factor -> decoder).
	torch::Tensor decode_scaled(torch::Tensor x)
	{
		TORCH_CHECK(cfg_.scaling_factor.has_value(), "decode_scaled: scaling_factor is not set");
		return decode(x / cfg_.scaling_factor.value());
	}

	std::tuple<torch::Tensor, torch::Tensor, std::map<std::string, torch::Tensor>> forward(torch::Tensor x, int global_step)
	{
		x = encoder_->forward(x);
		x = decoder_->forward(x);
		return std::make_tuple(x, torch::tensor(0), std::map<std::string, torch::Tensor>{});
	}
};
TORCH_MODULE(DCAE);



///
inline DCAEConfig dc_ae_f32c32(const std::string &name, const std::string &pretrained_path)
{
	DCAEConfig cfg;

	if (name == "dc-ae-f32c32-in-1.0" || name == "dc-ae-f32c32-mix-1.0")
	{
		cfg.encoder.latent_channels = 32;
		cfg.encoder.block_type = std::vector<std::string>{ "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
		cfg.encoder.width_list = { 128, 256, 512, 512, 1024, 1024 };
		cfg.encoder.depth_list = { 0, 4, 8, 2, 2, 2 };
		cfg.decoder.block_type = std::vector<std::string>{ "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
		cfg.decoder.width_list = { 128, 256, 512, 512, 1024, 1024 };
		cfg.decoder.depth_list = { 0, 5, 10, 2, 2, 2 };
		cfg.decoder.norm = std::vector<std::string>{ "bn2d", "bn2d", "bn2d", "trms2d", "trms2d", "trms2d" };
		cfg.decoder.act = std::vector<std::string>{ "relu", "relu", "relu", "silu", "silu", "silu" };
		cfg.scaling_factor = 0.3189;
	} else if (name == "dc-ae-f32c32-sana-1.0") {
		cfg.encoder.latent_channels = 32;
		cfg.encoder.block_type = std::vector<std::string>{ "ResBlock", "ResBlock", "ResBlock", "EViTS5_GLU", "EViTS5_GLU", "EViTS5_GLU" };
		cfg.encoder.width_list = { 128, 256, 512, 512, 1024, 1024 };
		cfg.encoder.depth_list = { 2, 2, 2, 3, 3, 3 };
		cfg.encoder.downsample_block_type = "Conv";

		cfg.decoder.latent_channels = 32;
		cfg.decoder.block_type = std::vector<std::string>{ "ResBlock", "ResBlock", "ResBlock", "EViTS5_GLU", "EViTS5_GLU", "EViTS5_GLU" };
		cfg.decoder.width_list = { 128, 256, 512, 512, 1024, 1024 };
		cfg.decoder.depth_list = { 3, 3, 3, 3, 3, 3 };
		cfg.decoder.upsample_block_type = "InterpolateConv";
		cfg.decoder.norm = std::string("trms2d");
		cfg.decoder.act = std::string("silu");
		cfg.scaling_factor = 0.41407f;
	} else {
		throw std::runtime_error("Unknown model name '" + name + "'; supported: dc-ae-f32c32-in-1.0, dc-ae-f32c32-mix-1.0, dc-ae-f32c32-sana-1.0");
	}

	cfg.pretrained_path = pretrained_path;
	return cfg;
}


//def dc_ae_f64c128(name: str, pretrained_path : Optional[str] = None)->DCAEConfig:
//if name in["dc-ae-f64c128-in-1.0", "dc-ae-f64c128-mix-1.0"] :
//	cfg_str = (
//		"latent_channels=128 "
//		"encoder.block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU] "
//		"encoder.width_list=[128,256,512,512,1024,1024,2048] encoder.depth_list=[0,4,8,2,2,2,2] "
//		"decoder.block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU] "
//		"decoder.width_list=[128,256,512,512,1024,1024,2048] decoder.depth_list=[0,5,10,2,2,2,2] "
//		"decoder.norm=[bn2d,bn2d,bn2d,trms2d,trms2d,trms2d,trms2d] decoder.act=[relu,relu,relu,silu,silu,silu,silu]"
//		)
//else:
//raise NotImplementedError
//cfg = OmegaConf.from_dotlist(cfg_str.split(" "))
//cfg : DCAEConfig = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DCAEConfig), cfg))
//cfg.pretrained_path = pretrained_path
//return cfg



///
//DCAEConfig dc_ae_f64c128(const std::string& name, const std::optional<std::string>& pretrained_path = std::nullopt) {
//	DCAEConfig cfg;
//
//	if (name == "dc-ae-f64c128-in-1.0" || name == "dc-ae-f64c128-mix-1.0") {
//		cfg.encoder.latent_channels = 128;
//		cfg.encoder.block_type = { "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
//		cfg.encoder.width_list = { 128, 256, 512, 512, 1024, 1024, 2048 };
//		cfg.encoder.depth_list = { 0, 4, 8, 2, 2, 2, 2 };
//
//		cfg.decoder.latent_channels = 128;
//		cfg.decoder.block_type = { "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
//		cfg.decoder.width_list = { 128, 256, 512, 512, 1024, 1024, 2048 };
//		cfg.decoder.depth_list = { 0, 5, 10, 2, 2, 2, 2 };
//		cfg.decoder.norm = { "bn2d", "bn2d", "bn2d", "trms2d", "trms2d", "trms2d", "trms2d" };
//		cfg.decoder.act = { "relu", "relu", "relu", "silu", "silu", "silu", "silu" };
//	}
//	else {
//		throw std::runtime_error("NotImplementedError");
//	}
//
//	cfg.pretrained_path = pretrained_path;
//	return cfg;
//}



//def dc_ae_f128c512(name: str, pretrained_path : Optional[str] = None)->DCAEConfig:
//if name in["dc-ae-f128c512-in-1.0", "dc-ae-f128c512-mix-1.0"] :
//	cfg_str = (
//		"latent_channels=512 "
//		"encoder.block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU] "
//		"encoder.width_list=[128,256,512,512,1024,1024,2048,2048] encoder.depth_list=[0,4,8,2,2,2,2,2] "
//		"decoder.block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU,EViT_GLU] "
//		"decoder.width_list=[128,256,512,512,1024,1024,2048,2048] decoder.depth_list=[0,5,10,2,2,2,2,2] "
//		"decoder.norm=[bn2d,bn2d,bn2d,trms2d,trms2d,trms2d,trms2d,trms2d] decoder.act=[relu,relu,relu,silu,silu,silu,silu,silu]"
//		)
//else:
//raise NotImplementedError
//cfg = OmegaConf.from_dotlist(cfg_str.split(" "))
//cfg : DCAEConfig = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DCAEConfig), cfg))
//cfg.pretrained_path = pretrained_path
//return cfg



///
//DCAEConfig dc_ae_f128c512(const std::string& name, const std::optional<std::string>& pretrained_path = std::nullopt) {
//	DCAEConfig cfg;
//
//	if (name == "dc-ae-f128c512-in-1.0" || name == "dc-ae-f128c512-mix-1.0") {
//		cfg.encoder.latent_channels = 512;
//		cfg.encoder.block_type = { "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
//		cfg.encoder.width_list = { 128, 256, 512, 512, 1024, 1024, 2048, 2048 };
//		cfg.encoder.depth_list = { 0, 4, 8, 2, 2, 2, 2, 2 };
//
//		cfg.decoder.latent_channels = 512;
//		cfg.decoder.block_type = { "ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU", "EViT_GLU" };
//		cfg.decoder.width_list = { 128, 256, 512, 512, 1024, 1024, 2048, 2048 };
//		cfg.decoder.depth_list = { 0, 5, 10, 2, 2, 2, 2, 2 };
//		cfg.decoder.norm = { "bn2d", "bn2d", "bn2d", "trms2d", "trms2d", "trms2d", "trms2d", "trms2d" };
//		cfg.decoder.act = { "relu", "relu", "relu", "silu", "silu", "silu", "silu", "silu" };
//	}
//	else {
//		throw std::runtime_error("NotImplementedError");
//	}
//
//	cfg.pretrained_path = pretrained_path;
//	return cfg;
//}
